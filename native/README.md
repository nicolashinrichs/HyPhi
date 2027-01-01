# hyphi-native

1d Forman-Ricci curvature for HyPhi in C++, built with nanobind, scikit-build-core and CMake. The CPU
version computes in float64. Two optional versions run on NVIDIA GPUs (CUDA, float64) and on Apple GPUs
(Metal, float32).

Building it does not change the pure-Python package `hyphi`. `hyphi.backends.NativeExtBackend` imports
the extension when it is installed and uses NumPy otherwise.

## Formula

For undirected edges `(ei[k], ej[k])` with weight `we[k]` and node weights 1:

```
inv_sqrt[k] = 1 / sqrt(we[k])
S[v]        = sum of inv_sqrt[k] over all edges k incident to node v
curv[k]     = 4 - sqrt(we[k]) * (S[ei[k]] + S[ej[k]])
```

In float64 this agrees with `GraphRicciCurvature.FormanRicci(method="1d")` to 1e-13. The NumPy, CuPy and
MLX backends of `hyphi.backends` use the same formula.

## Interface

```python
import numpy as np
import hyphi_native

hyphi_native.has_cuda()   # was the CUDA version compiled in?
hyphi_native.has_metal()  # was the Metal version compiled in?

n_nodes = 5
ei = np.array([0, 1, 2, 3], dtype=np.int32)
ej = np.array([1, 2, 3, 4], dtype=np.int32)
we = np.array([1.0, 2.0, 0.5, 1.5], dtype=np.float64)

curv = hyphi_native.forman_1d(n_nodes, ei, ej, we, device="cpu")  # float64[E]
```

`device` is `"cpu"`, `"cuda"` or `"metal"`. `ei` and `ej` are contiguous int32 arrays and `we` a contiguous
float64 array, all of length E. The result has one float64 value per edge, in the order of the input. A
device that was not compiled in, or is not present, raises a `RuntimeError`, which the Python wrapper
catches to compute on the CPU.

| Device | dtype | Agreement with the float64 reference |
|--------|-------|--------------------------------------|
| cpu    | float64 | ~1e-13 |
| cuda   | float64 | ~1e-13 expected |
| metal  | float32 | ~1e-6 relative |

## Build

CPU only:

```
pip install ./native
```

With CUDA (needs the CUDA Toolkit):

```
pip install ./native -C cmake.define.HYPHI_NATIVE_CUDA=ON
```

With Metal (needs Apple Silicon and a checkout of metal-cpp):

```
METAL_CPP_DIR=/path/to/metal-cpp pip install ./native \
  -C cmake.define.HYPHI_NATIVE_METAL=ON \
  -C cmake.define.HYPHI_METAL_CPP_DIR=/path/to/metal-cpp
```

Both options can be combined. If nvcc is missing, or the machine is not a Mac, the build warns and goes
on for the CPU only.

With the address and undefined-behaviour sanitizers:

```
pip install ./native -C cmake.define.HYPHI_NATIVE_SANITIZE=ON
```

## Status

The CPU version, the bindings and the packaging build on any machine with a C++ compiler and Python. The
Metal version has been built and compared with NumPy on an Apple M1 Pro. The CUDA version has not been
compiled or run yet. Before using a GPU version, build it on the target machine and run
`python native/parity/bench_native.py`, which compares every compiled device with a NumPy reference.

## Files

```
native/
  CMakeLists.txt              build, with the CUDA and Metal options
  pyproject.toml              packaging
  NATIVE_BACKEND_DESIGN.md    data layout, kernels, precision, binding, build options
  src/
    forman.hpp                declarations
    core.cpp                  CPU version and device dispatcher
    bindings.cpp              nanobind module hyphi_native
    cuda/forman_cuda.{hpp,cu}      CUDA version
    metal/forman_metal.{hpp,cpp}   Metal version
    metal/forman.metal             the Metal shader as a separate file
  parity/
    bench_native.py           comparison with NumPy, and timing
```
