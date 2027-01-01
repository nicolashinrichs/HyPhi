// 1d Forman-Ricci curvature: Apple Metal compute kernels (MSL, float32).
//
// Authored by Felipe Engelberger.
//
// Formula in forman.hpp. The build uses the copy of these kernels in forman_metal.cpp.
//
// Edges that share a node add to the same S, so the addition has to be atomic.
// k_accumulate_S uses atomic_float, which needs Metal 3.0. k_accumulate_S_cas is for older
// versions: a compare-and-swap loop on the bits of the float. The order of the additions is
// not fixed, which changes the last bits only. The host sets S to zero and picks the kernel.

#include <metal_stdlib>
using namespace metal;

// Kernel 1, one thread per edge: add 1 / sqrt(we[k]) to S at both ends (Metal 3.0+).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 300)
kernel void k_accumulate_S(
    device const int*    ei        [[buffer(0)]],
    device const int*    ej        [[buffer(1)]],
    device const float*  we        [[buffer(2)]],
    device atomic_float* S         [[buffer(3)]],
    constant uint&       n_edges   [[buffer(4)]],
    uint                 gid       [[thread_position_in_grid]])
{
    if (gid >= n_edges) {
        return;
    }
    // 1 / sqrt(w) and not rsqrt(w), which is an approximation.
    const float inv_sqrt = 1.0f / sqrt(we[gid]);
    const int u = ei[gid];
    const int v = ej[gid];
    atomic_fetch_add_explicit(&S[u], inv_sqrt, memory_order_relaxed);
    atomic_fetch_add_explicit(&S[v], inv_sqrt, memory_order_relaxed);
}
#endif

// Atomic float add for older versions of Metal, by compare-and-swap on the bits.
inline void atomic_add_float_cas(device atomic_uint* cell, float value)
{
    uint expected = atomic_load_explicit(cell, memory_order_relaxed);
    for (;;) {
        const float desired_f = as_type<float>(expected) + value;
        const uint  desired_u = as_type<uint>(desired_f);
        if (atomic_compare_exchange_weak_explicit(
                cell, &expected, desired_u,
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
        // `expected` now holds the current value; try again.
    }
}

kernel void k_accumulate_S_cas(
    device const int*    ei        [[buffer(0)]],
    device const int*    ej        [[buffer(1)]],
    device const float*  we        [[buffer(2)]],
    device atomic_uint*  S         [[buffer(3)]],  // the bits of a float
    constant uint&       n_edges   [[buffer(4)]],
    uint                 gid       [[thread_position_in_grid]])
{
    if (gid >= n_edges) {
        return;
    }
    const float inv_sqrt = 1.0f / sqrt(we[gid]);
    const int u = ei[gid];
    const int v = ej[gid];
    atomic_add_float_cas(&S[u], inv_sqrt);
    atomic_add_float_cas(&S[v], inv_sqrt);
}

// Kernel 2, one thread per edge: out[k] = 4 - sqrt(we[k]) * (S[ei[k]] + S[ej[k]]), from the
// finished S.
kernel void k_edge_curv(
    device const int*   ei        [[buffer(0)]],
    device const int*   ej        [[buffer(1)]],
    device const float* we        [[buffer(2)]],
    device const float* S         [[buffer(3)]],
    device float*       out       [[buffer(4)]],
    constant uint&      n_edges   [[buffer(5)]],
    uint                gid       [[thread_position_in_grid]])
{
    if (gid >= n_edges) {
        return;
    }
    const int u = ei[gid];
    const int v = ej[gid];
    out[gid] = 4.0f - sqrt(we[gid]) * (S[u] + S[v]);
}
