# Accelerating curvature computation

`hyphi.backends` computes 1d Forman-Ricci curvature with array operations on the CPU, on NVIDIA GPUs
(CUDA) and on Apple GPUs (Metal), and augmented Forman-Ricci curvature on the CPU. This page gives the
formulas, the agreement with GraphRicciCurvature, the speed, and the helpers for large runs. The
measurements come from `experiments/scripts/bench_curvature_backends.py`.

## 1. Where the time goes

`hyphi.modeling.graph_curvatures.compute_frc_vec` calls `GraphRicciCurvature.FormanRicci` once per
graph. On a graph with 1000 nodes and 25000 edges, the size of the NeurReps simulations, most of the
time goes into the look-ups `self.G[u][v][weight]` of the loop over the edges, roughly 2.6 million per
graph, with about 13.75 million Python calls in all. The full sweep of 200 replications takes about 2.7
hours on one core.

1d Forman-Ricci curvature has a closed form of a few array operations, which also runs on a GPU.

## 2. The formulas

For an undirected graph with edge weight `w(e)` on edge `e = (u, v)` and node weights 1, the default of
`GraphRicciCurvature`, 1d Forman-Ricci curvature is

```
F(u, v) = w(e) * ( 1/w(e) + 1/w(e)
                   - sum_{x ~ u, x != v} 1 / sqrt(w(e) * w(u, x))
                   - sum_{y ~ v, y != u} 1 / sqrt(w(e) * w(v, y)) )
```

With the sum `S(u) = sum_{x ~ u} 1 / sqrt(w(u, x))` per node this becomes

```
F(u, v) = 4 - sqrt(w(e)) * ( S(u) + S(v) )                              (1d)
```

Augmented Forman-Ricci curvature (AFRC) also needs the triangles of every edge. The NumPy backend
computes them with sparse matrix products (`A @ A` for triangle counts, `B @ B` with
`B[u, x] = w(u, x)^(-2/3)` for the area-face sums, `M @ A` for the face-restricted weight sums with
`M[u, x] = 1 / sqrt(w(u, x))`):

```
F_aug(u, v) = w(e)^(4/3) * sum_x (w(u, x) w(v, x))^(-2/3)
              + 2 - sqrt(w(e)) * |T_u + T_v|                              (augmented, area faces)
F_aug(u, v) = |face| * w(e)^2 + 2 - sqrt(w(e)) * |T_u + T_v|            (augmented, unit faces)
```

Area faces (`face_weight="area"`, the default since 2.3.0) make the curvature invariant to a common
gain on all weights (see [Gain invariance](gain-invariance.md)). Unit faces give the
`GraphRicciCurvature` value. The reference backend computes unit faces only and falls back to NumPy for
area faces. The two agree on binary graphs.

## 3. Architecture

```
hyphi.backends
  base.CurvatureBackend        abstract interface (name, device_kind, compute_dtype,
                               is_available, forman_curvature)
  graph_io.GraphArrays         structure-of-arrays boundary (ei, ej, we, node_order)
  cpu_numpy.NumpyBackend       vectorized NumPy, float64, 1d + augmented
  cuda_cupy.CupyBackend        CuPy on NVIDIA CUDA, float64, 1d
  metal_mlx.MlxBackend         MLX on Apple Metal, float32, 1d
  native_ext.NativeExtBackend  optional compiled hyphi_native (C++/CUDA/Metal)
  reference_networkx.NetworkxBackend  GraphRicciCurvature, the reference
  capabilities.detect / recommend_backend / install_hint   per-machine selection
  hpc.limit_blas_threads / resolve_concurrency / map_curvature_series / CurvatureStore
```

NumPy, CuPy and MLX run the same formula with another array module. `get_backend` and
`forman_curvature` select a backend by name, by the environment variable `HYPHI_BACKEND`, or with
`backend="auto"`, which takes the fastest accelerator of the machine. The GPU backends implement 1d
curvature only; other methods are computed by the NumPy backend, which is the default.

## 4. Agreement with GraphRicciCurvature

The NumPy backend agrees with `GraphRicciCurvature` to machine precision. The Metal backend computes in
float32, because Metal has no general float64 support, and agrees to float32 precision. The tests in
`code/tests/test_backends.py` require differences below `1e-10` in float64. The table was measured on
macOS 15.5, Apple Silicon (arm64), 14 logical cores, with Python 3.13.5, NumPy 1.26.4, NetworkX 3.6.1
and MLX 0.31.2; the machine has no CUDA device.

| Graph | nodes | edges | backend | dtype | max abs err | max rel err | Pearson r |
|---|---|---|---|---|---|---|---|
| WS-small | 200 | 600 | numpy | float64 | 8.88e-15 | 8.28e-16 | 1.000000 |
| WS-small | 200 | 600 | mlx | float32 | 2.96e-06 | 3.05e-07 | 1.000000 |
| WS-med | 1000 | 5000 | numpy | float64 | 1.42e-14 | 6.76e-16 | 1.000000 |
| WS-med | 1000 | 5000 | mlx | float32 | 6.01e-06 | 3.12e-07 | 1.000000 |
| WS-large | 2000 | 12000 | numpy | float64 | 2.13e-14 | 7.27e-16 | 1.000000 |
| WS-large | 2000 | 12000 | mlx | float32 | 8.22e-06 | 3.05e-07 | 1.000000 |
| WS-dense | 1000 | 25000 | numpy | float64 | 1.14e-13 | 7.79e-16 | 1.000000 |
| WS-dense | 1000 | 25000 | mlx | float32 | 4.84e-05 | 4.62e-07 | 1.000000 |

### 4.1 Self-loops

The graphs of the table have no self-loops. The shipped Kuramoto connectome graphs carry one per node
(the PLV diagonal is 1.0). A self-loop is not a 1-simplex in the Forman sense, and since 2.2.0 the
curvature functions drop it. On a shipped connectome window (152 nodes, 11628 edges of which 152 are
self-loops) `compute_frc` and `hyphi.backends` both return 11476 values that agree to round-off
(largest difference 4.5e-13).

`forman_curvature(..., annotate=True)` returns a copy of the graph without self-loops and with the
curvature on every edge. It also works with string labels.

## 5. Speed

### 5.1 One graph, median wall time

| Graph | nodes | edges | numpy (CPU f64) | networkx (ref) | mlx (Metal f32) |
|---|---|---|---|---|---|
| WS-small | 200 | 600 | 0.01 ms | 3.50 ms | 0.23 ms |
| WS-med | 1000 | 5000 | 0.03 ms | 38.49 ms | 0.61 ms |
| WS-large | 2000 | 12000 | 0.08 ms | 159.08 ms | 0.70 ms |
| WS-dense | 1000 | 25000 | 1.31 ms | 745.68 ms | 0.56 ms |

On the dense graph with 1000 nodes the NumPy backend is about 570x faster than the reference and the
Metal backend about 1330x. On small and sparse graphs NumPy is faster than Metal, because starting the
GPU and copying the data take longer than the computation. Use NumPy for those and Metal for large dense
graphs; `backend="auto"` is not always the fastest choice at small sizes.

### 5.2 A series of 40 graphs with 1000 nodes

| Path | total time | per graph | speedup vs reference |
|---|---|---|---|
| NetworkX reference (sequential) | 2.19 s | 54.8 ms | 1.0x |
| NumPy vectorized (sequential) | 0.050 s | 1.24 ms | 44x |
| MLX Metal GPU (sequential) | 0.067 s | 1.67 ms | 33x |
| NumPy vectorized + 14-core multiprocessing | 0.222 s | 5.56 ms | 10x |

Array operations give most of the gain: 44x on the series and up to 570x on one dense graph. Several
processes help the slow reference, but not the NumPy backend: starting them and copying the graphs takes
longer than the computation.

## 6. Precision

| Backend | Device | dtype | Agreement with the reference |
|---|---|---|---|
| networkx | CPU | float64 | the reference |
| numpy | CPU | float64 | machine precision (<= 1e-13 abs) |
| cupy | NVIDIA CUDA | float64 | machine precision (expected, not measured) |
| mlx | Apple Metal | float32 | ~1e-6 relative |
| native (cpu) | CPU C++ | float64 | machine precision |
| native (cuda) | CUDA C++ | float64 | machine precision (expected, not measured) |
| native (metal) | Metal C++ | float32 | ~1e-6 relative |

Use a float64 backend (numpy, cupy, native cpu or cuda) for numbers that have to be reproduced exactly,
and a Metal backend when the speed on large series matters more than the last digits. The entropies and
quantiles of the curvature are insensitive to float32 round-off.

## 7. Installation

`pip install 'hyphi[accel]'` installs the accelerator of the machine: MLX on Apple Silicon and
`cupy-cuda12x` on x86_64 Linux and Windows.

```
pip install 'hyphi[accel]'   # auto-selects: MLX on Apple Silicon, CuPy on x86_64 Linux/Windows
pip install 'hyphi[metal]'   # Apple Metal only
pip install 'hyphi[cuda]'    # NVIDIA CUDA 12 only (use cupy-cuda11x for a CUDA 11 toolkit)
pip install 'hyphi[hpc]'     # h5py for the HDF5 curvature store
python -m hyphi.backends      # show what this machine supports and what to install
python -m hyphi.backends --bench   # also compare and time the backends
```

`cupy-cuda12x` needs the CUDA 12 runtime. On a machine with CUDA 11 install `cupy-cuda11x` instead;
`pip` cannot detect this.

## 8. Large runs (`hyphi.backends.hpc`)

With many dyads, trials and windows, competing threads and the number of files take more time than the
curvature.

- `limit_blas_threads()` sets BLAS and OpenMP to one thread per process, and
  `resolve_concurrency(n_procs, n_items)` returns a pair `(outer, inner)` with `outer * inner <= cores`
  for a process pool with threads inside.
- `map_curvature_series(graphs, backend=..., n_procs=...)` computes a series with the chosen backend.
  One process is usually fastest; several help the reference backend or very large graphs. The GPU
  backends (`mlx`, `cupy`, `native`) always run in one process, also with `n_procs > 1`, because a
  device context does not survive `fork` or `forkserver`.
- `CurvatureStore` writes the results into one compressed HDF5 file (gzip with the shuffle filter)
  instead of one file per window, which helps on network file systems such as Lustre, GPFS and NFS. In a
  SLURM array job each task writes its own file, and `CurvatureStore.merge_shards` joins them.

## 9. The native extension (`native/`)

`native/` holds a C++ version of the 1d formula, built with nanobind and scikit-build-core: for the CPU
(`core.cpp`, float64), for CUDA (`src/cuda/forman_cuda.cu`, float64) and for Metal (`src/metal/`,
float32). It has the functions `forman_1d`, `has_cuda` and `has_metal`, which the Python class
`NativeExtBackend` calls. It is optional: `pip install hyphi` needs no compiler, and the array backends
compute the same.

```
pip install ./native                                       # CPU only
pip install ./native -C cmake.define.HYPHI_NATIVE_CUDA=ON  # + CUDA (needs nvcc, Pascal+ GPU)
pip install ./native -C cmake.define.HYPHI_NATIVE_METAL=ON # + Metal (Apple Silicon, Xcode)
```

The Metal version agrees with NumPy to float32 precision on an Apple M1 Pro. The CUDA version has not been
compiled or run yet. `native/parity/bench_native.py` compares every compiled device with a NumPy reference
and fails if the largest absolute error reaches 1e-10 (float64) or 1e-3 (Metal, float32). Run it on the
target machine before using a GPU version.

## 10. Reproducing the tables

```
# what this machine supports, with a quick comparison of the backends
python -m hyphi.backends --bench

# the tables of this page
python experiments/scripts/bench_curvature_backends.py

# the tests of the backends
pytest code/tests/test_backends.py -v

# the native extension, after building it
python native/parity/bench_native.py
```
