// 1d Forman-Ricci curvature: Apple Metal host (metal-cpp, float32).
//
// Authored by Felipe Engelberger.
//
// Formula in forman.hpp.
//
// The Metal shader is embedded as a string and compiled at runtime with
// MTL::Device::newLibrary, so the build needs no .metallib. On devices with Metal 3.0 the
// sum over the edges uses atomic_float, on older ones a compare-and-swap loop on
// atomic_uint (see forman.metal).

#include "forman_metal.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// metal-cpp: one file of the build has to define the private implementations.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>

namespace hyphi_native {

namespace {

// The shader source, with the kernels of src/metal/forman.metal.
constexpr const char* kFormanMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

// Native atomic-float scatter add (Metal 3.0+).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 300)
kernel void k_accumulate_S(
    device const int*    ei        [[buffer(0)]],
    device const int*    ej        [[buffer(1)]],
    device const float*  we        [[buffer(2)]],
    device atomic_float* S         [[buffer(3)]],
    constant uint&       n_edges   [[buffer(4)]],
    uint                 gid       [[thread_position_in_grid]])
{
    if (gid >= n_edges) { return; }
    const float inv_sqrt = 1.0f / sqrt(we[gid]);  // exact, matches every other backend (rsqrt is approximate)
    const int u = ei[gid];
    const int v = ej[gid];
    atomic_fetch_add_explicit(&S[u], inv_sqrt, memory_order_relaxed);
    atomic_fetch_add_explicit(&S[v], inv_sqrt, memory_order_relaxed);
}
#endif

// Portable atomic_uint compare-and-swap bit-cast float add (older Metal).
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
    }
}

kernel void k_accumulate_S_cas(
    device const int*    ei        [[buffer(0)]],
    device const int*    ej        [[buffer(1)]],
    device const float*  we        [[buffer(2)]],
    device atomic_uint*  S         [[buffer(3)]],
    constant uint&       n_edges   [[buffer(4)]],
    uint                 gid       [[thread_position_in_grid]])
{
    if (gid >= n_edges) { return; }
    const float inv_sqrt = 1.0f / sqrt(we[gid]);  // exact, matches every other backend (rsqrt is approximate)
    const int u = ei[gid];
    const int v = ej[gid];
    atomic_add_float_cas(&S[u], inv_sqrt);
    atomic_add_float_cas(&S[v], inv_sqrt);
}

// Per-edge curvature from the completed node-sum S (no atomics).
kernel void k_edge_curv(
    device const int*   ei        [[buffer(0)]],
    device const int*   ej        [[buffer(1)]],
    device const float* we        [[buffer(2)]],
    device const float* S         [[buffer(3)]],
    device float*       out       [[buffer(4)]],
    constant uint&      n_edges   [[buffer(5)]],
    uint                gid       [[thread_position_in_grid]])
{
    if (gid >= n_edges) { return; }
    const int u = ei[gid];
    const int v = ej[gid];
    out[gid] = 4.0f - sqrt(we[gid]) * (S[u] + S[v]);
}
)MSL";

// Owner of a metal-cpp object that came from a new* call; releases it at the end of its
// scope.
template <typename T>
class MtlOwned {
public:
    MtlOwned() = default;
    explicit MtlOwned(T* p) : ptr_(p) {}
    ~MtlOwned() { if (ptr_) ptr_->release(); }
    MtlOwned(const MtlOwned&) = delete;
    MtlOwned& operator=(const MtlOwned&) = delete;
    MtlOwned(MtlOwned&& o) noexcept : ptr_(o.ptr_) { o.ptr_ = nullptr; }
    MtlOwned& operator=(MtlOwned&& o) noexcept {
        if (this != &o) {
            if (ptr_) ptr_->release();
            ptr_ = o.ptr_;
            o.ptr_ = nullptr;
        }
        return *this;
    }
    T* get() const { return ptr_; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
};

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("hyphi_native Metal backend: " + what);
}

// Whether the device supports Metal 3.0, which has an atomic float add.
bool supports_metal3(MTL::Device* device) {
    return device->supportsFamily(MTL::GPUFamilyMetal3);
}

// Build a compute pipeline state for a named function in `library`.
MtlOwned<MTL::ComputePipelineState> make_pipeline(MTL::Device* device,
                                                  MTL::Library* library,
                                                  const char* fn_name) {
    NS::String* name =
        NS::String::string(fn_name, NS::StringEncoding::UTF8StringEncoding);
    MtlOwned<MTL::Function> fn(library->newFunction(name));
    if (!fn) {
        fail(std::string("kernel function '") + fn_name +
             "' not found in the compiled Metal library");
    }
    NS::Error* err = nullptr;
    MtlOwned<MTL::ComputePipelineState> pso(
        device->newComputePipelineState(fn.get(), &err));
    if (!pso) {
        std::string msg = err ? err->localizedDescription()->utf8String()
                              : "unknown error";
        fail(std::string("could not create compute pipeline for '") + fn_name +
             "': " + msg);
    }
    return pso;
}

// Allocate a shared-storage buffer of `bytes`, optionally copying `src` in.
MtlOwned<MTL::Buffer> make_buffer(MTL::Device* device, std::size_t bytes,
                                  const void* src) {
    // Metal rejects buffers of length 0.
    const std::size_t alloc = bytes == 0 ? 1 : bytes;
    MtlOwned<MTL::Buffer> buf(
        device->newBuffer(alloc, MTL::ResourceStorageModeShared));
    if (!buf) {
        fail("failed to allocate a shared MTL buffer (" +
             std::to_string(alloc) + " bytes)");
    }
    if (src && bytes > 0) {
        std::memcpy(buf.get()->contents(), src, bytes);
    } else {
        std::memset(buf.get()->contents(), 0, alloc);
    }
    return buf;
}

// Dispatch `count` threads for `pso`. The buffers must be bound before.
void dispatch_1d(MTL::ComputeCommandEncoder* enc,
                 MTL::ComputePipelineState* pso, std::size_t count) {
    NS::UInteger tg = pso->maxTotalThreadsPerThreadgroup();
    if (tg == 0) tg = 1;
    if (tg > count && count > 0) tg = count;
    if (tg == 0) tg = 1;
    const MTL::Size grid = MTL::Size::Make(count == 0 ? 1 : count, 1, 1);
    const MTL::Size group = MTL::Size::Make(tg, 1, 1);
    enc->dispatchThreads(grid, group);
}

}  // namespace

bool metal_device_available() {
    MtlOwned<MTL::Device> device(MTL::CreateSystemDefaultDevice());
    return static_cast<bool>(device);
}

void compute_forman_1d_metal(std::size_t n_nodes,
                             const std::int32_t* ei,
                             const std::int32_t* ej,
                             const double* we,
                             std::size_t n_edges,
                             double* out) {
    if (n_edges == 0) {
        return;
    }

    MtlOwned<MTL::Device> device(MTL::CreateSystemDefaultDevice());
    if (!device) {
        fail("no Metal device is available "
             "(MTL::CreateSystemDefaultDevice returned null). "
             "This machine has no usable Apple GPU; use the CPU backend.");
    }

    // Compile the shader.
    NS::String* src = NS::String::string(kFormanMslSource,
                                         NS::StringEncoding::UTF8StringEncoding);
    NS::Error* lib_err = nullptr;
    MtlOwned<MTL::Library> library(
        device.get()->newLibrary(src, nullptr, &lib_err));
    if (!library) {
        std::string msg = lib_err ? lib_err->localizedDescription()->utf8String()
                                   : "unknown error";
        fail("failed to compile the embedded Metal library: " + msg);
    }

    const bool use_native = supports_metal3(device.get());
    const char* accum_fn = use_native ? "k_accumulate_S" : "k_accumulate_S_cas";

    MtlOwned<MTL::ComputePipelineState> pso_accum =
        make_pipeline(device.get(), library.get(), accum_fn);
    MtlOwned<MTL::ComputePipelineState> pso_curv =
        make_pipeline(device.get(), library.get(), "k_edge_curv");

    MtlOwned<MTL::CommandQueue> queue(device.get()->newCommandQueue());
    if (!queue) {
        fail("could not create a Metal command queue");
    }

    // Upload the edge arrays, the weights in float32.
    std::vector<float> we_f(n_edges);
    for (std::size_t k = 0; k < n_edges; ++k) {
        we_f[k] = static_cast<float>(we[k]);
    }

    MtlOwned<MTL::Buffer> buf_ei =
        make_buffer(device.get(), n_edges * sizeof(std::int32_t), ei);
    MtlOwned<MTL::Buffer> buf_ej =
        make_buffer(device.get(), n_edges * sizeof(std::int32_t), ej);
    MtlOwned<MTL::Buffer> buf_we =
        make_buffer(device.get(), n_edges * sizeof(float), we_f.data());

    // S starts at zero; the bits of 0.0f are those of 0u, so both kernels can use it.
    MtlOwned<MTL::Buffer> buf_S =
        make_buffer(device.get(), n_nodes * sizeof(float), nullptr);

    MtlOwned<MTL::Buffer> buf_out =
        make_buffer(device.get(), n_edges * sizeof(float), nullptr);

    const std::uint32_t n_edges_u = static_cast<std::uint32_t>(n_edges);

    // Both kernels go into one command buffer, the second after the first.
    MTL::CommandBuffer* cmd = queue.get()->commandBuffer();  // autoreleased
    if (!cmd) {
        fail("could not create a Metal command buffer");
    }
    MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
    if (!enc) {
        fail("could not create a Metal compute command encoder");
    }

    // Kernel 1: the sums S.
    enc->setComputePipelineState(pso_accum.get());
    enc->setBuffer(buf_ei.get(), 0, 0);
    enc->setBuffer(buf_ej.get(), 0, 1);
    enc->setBuffer(buf_we.get(), 0, 2);
    enc->setBuffer(buf_S.get(), 0, 3);
    enc->setBytes(&n_edges_u, sizeof(n_edges_u), 4);
    dispatch_1d(enc, pso_accum.get(), n_edges);

    // Kernel 2 must see what kernel 1 wrote to S.
    enc->memoryBarrier(MTL::BarrierScopeBuffers);

    // Kernel 2: the curvature of every edge.
    enc->setComputePipelineState(pso_curv.get());
    enc->setBuffer(buf_ei.get(), 0, 0);
    enc->setBuffer(buf_ej.get(), 0, 1);
    enc->setBuffer(buf_we.get(), 0, 2);
    enc->setBuffer(buf_S.get(), 0, 3);
    enc->setBuffer(buf_out.get(), 0, 4);
    enc->setBytes(&n_edges_u, sizeof(n_edges_u), 5);
    dispatch_1d(enc, pso_curv.get(), n_edges);

    enc->endEncoding();
    cmd->commit();
    cmd->waitUntilCompleted();

    if (cmd->status() == MTL::CommandBufferStatusError) {
        NS::Error* err = cmd->error();
        std::string msg = err ? err->localizedDescription()->utf8String()
                              : "unknown error";
        fail("Metal command buffer execution failed: " + msg);
    }

    // Widen the result to float64.
    const float* out_f = static_cast<const float*>(buf_out.get()->contents());
    for (std::size_t k = 0; k < n_edges; ++k) {
        out[k] = static_cast<double>(out_f[k]);
    }
}

}  // namespace hyphi_native
