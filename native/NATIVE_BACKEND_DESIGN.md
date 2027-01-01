# Design of the native backend

`hyphi_native` computes 1d Forman-Ricci curvature in C++ for the `CurvatureBackend` interface of
`code/hyphi/backends/base.py`. Augmented Forman-Ricci and Ollivier-Ricci curvature stay in Python. The
formula, the interface and the build commands are in [README.md](README.md).

## Data layout

A graph is three parallel arrays and a node count, as in `GraphArrays` of
`code/hyphi/backends/graph_io.py`:

```
n_nodes : int                      number of graph nodes
ei, ej  : int32[E]                 the two ends of each edge, values in [0, n_nodes)
we      : float64[E]               edge weights, strictly positive
```

The sums `S` are `float64[n_nodes]` on the CPU and with CUDA, and `float32[n_nodes]` with Metal. The result
is `float64[E]` in the order of the edges. Lengths and types are checked in the nanobind layer. The CUDA
and Metal entries take plain pointers and lengths, because their files are built by other compilers and
must not depend on the ABI of `<span>`.

## Kernels

Two passes over the edges:

1. Add `1 / sqrt(we[k])` to `S[ei[k]]` and `S[ej[k]]`.
2. Write `out[k] = 4 - sqrt(we[k]) * (S[ei[k]] + S[ej[k]])`.

On a GPU each edge is one thread. Edges that share a node add to the same `S`, so the first pass uses
atomic additions. CUDA runs 256 threads per block and needs compute capability 6.0 (Pascal) for
`atomicAdd` on doubles. Metal uses `atomic_float` from version 3.0 on and a compare-and-swap loop before.

## Precision and reproducibility

The CPU version adds in the order of the edges, so it returns the same bits in every run. On a GPU the
order of the atomic additions is not fixed. In float64 (CUDA) this is rounding, far below the tolerance of
1e-10. Metal has no general float64 support and computes in float32, with a relative error of the order of
1e-6.

`parity/bench_native.py` compares every compiled device with the same formula in NumPy on weighted
Watts-Strogatz graphs. The largest absolute error must be below 1e-10 for the CPU and CUDA and below 1e-3
for Metal. The NumPy formula is compared with GraphRicciCurvature in `code/tests/test_backends.py`.

## Python binding

nanobind passes the input arrays without a copy and accepts contiguous CPU arrays of the stated types only:

```cpp
using EdgeIdx = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using EdgeW   = nb::ndarray<const double,  nb::ndim<1>, nb::c_contig, nb::device::cpu>;

forman_1d(int n_nodes, EdgeIdx ei, EdgeIdx ej, EdgeW we, std::string device = "cpu")
    -> float64 ndarray[E];
has_cuda() -> bool;
has_metal() -> bool;
```

The output array owns its memory through an `nb::capsule`. `forman_1d_dispatch` in `core.cpp` passes the
call to the requested device and throws if that device was not compiled in or is not present.
`hyphi.backends.NativeExtBackend` catches the error and computes on the CPU.

## Build options

| Options | Command | Compiles | has_cuda / has_metal |
|---------|---------|----------|----------------------|
| none | `pip install ./native` | core + bindings | False / False |
| CUDA | `pip install ./native -C cmake.define.HYPHI_NATIVE_CUDA=ON` | + `forman_cuda.cu` | True / False |
| Metal | `... -C cmake.define.HYPHI_NATIVE_METAL=ON` | + `forman_metal.cpp` | False / True |
| CUDA and Metal | both defines | + both | True / True |
| sanitizers | `... -C cmake.define.HYPHI_NATIVE_SANITIZE=ON` | core + bindings (ASan/UBSan) | False / False |

The extension is built for the stable ABI, so one wheel per platform serves all Python minor versions. The
Metal shader is embedded as a string and compiled at runtime, so no `.metallib` is needed;
`src/metal/forman.metal` is a separate copy of it. The headers of metal-cpp are found through
`HYPHI_METAL_CPP_DIR` or the environment variable `METAL_CPP_DIR`.

The CUDA version has not been compiled or run yet.
