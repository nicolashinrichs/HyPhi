# Benchmarks: time and memory

This page gives the time and the memory that the curvatures, the entropy estimators and the graph null
models of HyPhi need on graphs of 64 and 128 nodes, measured with `scripts/benchmark_curvatures.py`
(see [Reproducing the figures](#reproducing-the-figures)). The module `hyphi.benchmarks` holds
comparison metrics for curvature features, not timings.
[Choosing a curvature](choosing-a-curvature.md) says what each curvature reads from a graph.

## What was measured

The graphs are seeded random graphs with 64 and 128 nodes, undirected and without self-loops. A share
of the node pairs, the density (0.05, 0.10, 0.20 or 0.30), carries an edge with a weight drawn
uniformly between 0.05 and 1. Each size and density has a series of 300 graphs, one per window.

One call processes one graph. A case is called on one graph after the other until the series ends or a
time cap is reached, so a slow case is timed on fewer graphs (at least 13). The time is the wall time
of the fastest call. Memory is what `tracemalloc` traces during one call: the Python objects and NumPy
arrays of the calling process, without the memory of compiled libraries or of pool workers.

The machine is an Apple silicon laptop with 10 cores. Every case runs in one process with one thread
per maths library, except the Ollivier-Ricci process pool, which uses every core. Other jobs were
running on the laptop. For the one-process cases the wall time and the CPU time of the fastest call
agree within 4 per cent; the pool figures depend on the load.

The versions are HyPhi 2.3.1, Python 3.12.13, NumPy 2.4.6, SciPy 1.18.1, NetworkX 3.7,
GraphRicciCurvature 0.5.3.1, POT 0.9.7.post1, networkit 11.3 and KDEpy 1.1.12.

## Time per graph

All times are in milliseconds per graph. A column is one size and density.

| Curvature | 64 nodes, 0.05 | 64 nodes, 0.10 | 64 nodes, 0.20 | 64 nodes, 0.30 | 128 nodes, 0.05 | 128 nodes, 0.10 | 128 nodes, 0.20 | 128 nodes, 0.30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| edges | 101 | 202 | 403 | 605 | 406 | 813 | 1,626 | 2,438 |
| 1d Forman-Ricci, `compute_frc(G)` | 0.673 | 1.60 | 4.38 | 8.73 | 3.35 | 8.87 | 29.6 | 66.5 |
| 1d Forman-Ricci, NumPy kernel, `backends.forman_curvature(G)` | 0.047 | 0.074 | 0.117 | 0.161 | 0.137 | 0.221 | 0.392 | 0.585 |
| Augmented Forman-Ricci, area faces, `compute_frc(G, method="augmented")` | 0.956 | 1.29 | 1.88 | 2.56 | 2.17 | 3.62 | 6.33 | 8.62 |
| Augmented Forman-Ricci, unit faces, `face_weight="unit"` | 0.734 | 1.71 | 4.44 | 8.40 | 3.40 | 9.54 | 31.0 | 64.5 |
| Ollivier-Ricci, `compute_orc(G)`, one process | 7.50 | 15.1 | 31.9 | 55.8 | 33.5 | 69.9 | 209 | 493 |

The entropy estimators are the entries of `hyphi.modeling.entropies.ESTIMATORS`. They were timed on
graphs that already carry 1d Forman-Ricci curvature, so the time is that of the estimator alone.

| Entropy estimator | 64 nodes, 0.05 | 64 nodes, 0.10 | 64 nodes, 0.20 | 64 nodes, 0.30 | 128 nodes, 0.05 | 128 nodes, 0.10 | 128 nodes, 0.20 | 128 nodes, 0.30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| edges | 101 | 202 | 403 | 605 | 406 | 813 | 1,626 | 2,438 |
| `vasicek` | 0.177 | 0.195 | 0.249 | 0.275 | 0.233 | 0.337 | 0.483 | 0.691 |
| `van_es` | 0.153 | 0.184 | 0.236 | 0.260 | 0.221 | 0.305 | 0.483 | 0.674 |
| `ebrahimi` | 0.168 | 0.192 | 0.234 | 0.278 | 0.232 | 0.321 | 0.479 | 0.656 |
| `correa` | 0.196 | 0.227 | 0.334 | 0.439 | 0.323 | 0.550 | 1.09 | 1.81 |
| `kozachenko` | 0.136 | 0.198 | 0.317 | 0.456 | 0.317 | 0.583 | 1.11 | 1.69 |
| `renyi` | 0.116 | 0.178 | 0.294 | 0.433 | 0.295 | 0.565 | 1.12 | 1.68 |
| `tsallis` | 0.115 | 0.171 | 0.288 | 0.428 | 0.296 | 0.558 | 1.12 | 1.68 |
| `histogram` | 0.101 | 0.120 | 0.150 | 0.185 | 0.151 | 0.220 | 0.347 | 0.435 |
| `von_neumann` | 0.337 | 0.373 | 0.441 | 0.486 | 1.09 | 1.21 | 1.50 | 1.65 |
| `kde_plugin` | 3.88 | 7.01 | 13.4 | 25.3 | 14.2 | 36.9 | 68.0 | 166 |
| `kde_renyi` | 3.97 | 7.23 | 16.8 | 23.8 | 14.3 | 35.8 | 76.3 | 169 |
| `kde_tsallis` | 3.88 | 7.35 | 15.4 | 26.0 | 15.0 | 39.6 | 75.7 | 177 |

| Null model | 64 nodes, 0.05 | 64 nodes, 0.10 | 64 nodes, 0.20 | 64 nodes, 0.30 | 128 nodes, 0.05 | 128 nodes, 0.10 | 128 nodes, 0.20 | 128 nodes, 0.30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| edges | 101 | 202 | 403 | 605 | 406 | 813 | 1,626 | 2,438 |
| `degree_preserving_rewire(G)` | 4.09 | 9.10 | 23.8 | 39.5 | 16.7 | 39.7 | 93.5 | 182 |
| `configuration_model_null(G)` | 0.458 | 0.794 | 1.54 | 2.09 | 1.59 | 3.07 | 5.62 | 8.16 |

## Ollivier-Ricci: one process or the process pool

GraphRicciCurvature computes Ollivier-Ricci curvature in a pool of worker processes, one per core,
which it starts anew for every graph. With the environment variable `HYPHI_ORC_SERIAL=1`, set before
HyPhi is imported, the same computation runs in one process, as it always does on a platform that
cannot fork a process. Both paths return the same curvature (`code/tests/test_orc_serial.py`).

| Ollivier-Ricci | 64 nodes, 0.05 | 64 nodes, 0.10 | 64 nodes, 0.20 | 64 nodes, 0.30 | 128 nodes, 0.05 | 128 nodes, 0.10 | 128 nodes, 0.20 | 128 nodes, 0.30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| edges | 101 | 202 | 403 | 605 | 406 | 813 | 1,626 | 2,438 |
| One process, wall time | 7.50 | 15.1 | 31.9 | 55.8 | 33.5 | 69.9 | 209 | 493 |
| Process pool, wall time | 45.3 | 55.6 | 53.1 | 78.4 | 90.9 | 70.5 | 127 | 210 |
| One process, CPU time | 7.50 | 15.1 | 31.9 | 55.8 | 33.4 | 69.8 | 208 | 483 |
| Process pool, CPU time | 96.3 | 109 | 140 | 166 | 155 | 214 | 384 | 684 |

- At 101 edges a pool call takes 45 ms of wall time and 96 ms of CPU time for a curvature that takes
  7.5 ms in one process. Up to about 600 edges the one-process path was faster, by a factor of 1.4
  to 6.
- At about 800 edges the two took the same wall time (70 ms), and at 1,626 and 2,438 edges the pool
  was 1.6 and 2.3 times faster.
- The pool used more CPU time at every size: 13 times as much at 101 edges, 1.4 times as much at
  2,438 edges.
- The pool figures depend on how many cores are free. Across three runs the fastest pool call at 2,438
  edges took between 210 and 575 ms, the fastest one-process call between 493 and 569 ms.

## Memory per call

| Peak memory in MiB | 64 nodes, 0.05 | 64 nodes, 0.10 | 64 nodes, 0.20 | 64 nodes, 0.30 | 128 nodes, 0.05 | 128 nodes, 0.10 | 128 nodes, 0.20 | 128 nodes, 0.30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| edges | 101 | 202 | 403 | 605 | 406 | 813 | 1,626 | 2,438 |
| 1d Forman-Ricci, `compute_frc` | 0.050 | 0.079 | 0.142 | 0.190 | 0.157 | 0.284 | 0.541 | 0.716 |
| 1d Forman-Ricci, NumPy kernel | 0.010 | 0.013 | 0.024 | 0.034 | 0.026 | 0.046 | 0.090 | 0.133 |
| Augmented Forman-Ricci, area faces | 0.105 | 0.157 | 0.272 | 0.385 | 0.316 | 0.548 | 1.02 | 1.43 |
| Augmented Forman-Ricci, unit faces | 0.050 | 0.079 | 0.142 | 0.190 | 0.157 | 0.284 | 0.541 | 0.716 |
| Ollivier-Ricci, one process | 0.246 | 0.294 | 0.439 | 0.608 | 0.904 | 1.12 | 1.84 | 2.61 |
| Ollivier-Ricci, process pool | 0.246 | 0.294 | 0.414 | 0.570 | 0.905 | 1.12 | 1.56 | 2.25 |
| `correa` | 0.089 | 0.236 | 0.586 | 1.03 | 0.590 | 1.56 | 4.15 | 7.52 |
| `von_neumann` | 0.128 | 0.128 | 0.128 | 0.128 | 0.504 | 0.504 | 0.504 | 0.504 |
| `kozachenko` | 0.017 | 0.029 | 0.052 | 0.075 | 0.052 | 0.099 | 0.192 | 0.285 |
| `kde_plugin` | 0.067 | 0.067 | 0.068 | 0.069 | 0.068 | 0.071 | 0.102 | 0.144 |
| `degree_preserving_rewire` | 0.059 | 0.080 | 0.169 | 0.207 | 0.184 | 0.272 | 0.698 | 0.899 |
| `configuration_model_null` | 0.115 | 0.168 | 0.274 | 0.363 | 0.334 | 0.577 | 1.02 | 1.36 |

The estimators that are not listed stay below 0.3 MiB.

## Reading the figures

### Curvature

- `compute_frc` computes 1d Forman-Ricci curvature with the loop of GraphRicciCurvature, which visits
  every neighbour of both ends of every edge. From 101 to 2,438 edges, 24 times as many, its time
  grows 99-fold, from 0.7 to 66 ms per graph.
- The NumPy kernel `hyphi.backends.forman_curvature` computes the same curvature, to rounding (see
  [Acceleration](acceleration.md)), in 0.05 to 0.6 ms, which is 14 to 114 times faster. It returns one
  array of edge values per graph or, with `annotate=True`, a copy of the graph that carries them. Use
  it for a series of windows.
- Augmented Forman-Ricci curvature with area faces, the default, takes 1 to 9 ms. It uses the NumPy
  kernel as well, and from about 200 edges it is cheaper than the 1d loop, up to 7.7 times. With unit
  faces it runs the library loop and costs what the 1d loop costs, within 10 per cent.
- Ollivier-Ricci curvature in one process takes 7.5 ms to 0.5 s per graph, 6 to 11 times the 1d loop
  and 8 to 57 times augmented Forman-Ricci with area faces.
- A series of 300 windows at 128 nodes and density 0.30 therefore takes about 0.2 s with the 1d
  kernel, 2.6 s with augmented Forman-Ricci (area faces), 20 s with the 1d loop and 2.5 minutes with
  Ollivier-Ricci in one process. At 64 nodes and density 0.10 the same series takes 0.02 s, 0.4 s,
  0.5 s and 4.5 s.

### When to compute Ollivier-Ricci in one process

Use one process for graphs below about 800 edges, and whenever several analyses run at the same time
or the machine is shared. The pool pays off for single graphs from about 1,600 edges on a machine that
is otherwise idle.

### Entropy estimators

The spacing estimators (`vasicek`, `van_es`, `ebrahimi`, `correa`), the nearest-neighbour estimators
(`kozachenko`, `renyi`, `tsallis`), `histogram` and `von_neumann` take 0.1 to 1.8 ms per graph, less
than any curvature above except the 1d kernel. The three KDE estimators take 4 to 177 ms per graph, 29
to 105 times the default `kozachenko` and 2.3 to 5.9 times the 1d loop, so with them the entropy sets
the run time.

### Graph null models

`degree_preserving_rewire` makes ten swaps per edge by default and takes 4 to 182 ms per graph.
`configuration_model_null`, a different null model, takes 0.5 to 8 ms. A thousand graphs of 128 nodes
at density 0.30 take about three minutes to rewire, or eight seconds to draw from the configuration
model.

### Memory

No case needs more than 8 MiB during a call at these sizes. What adds up over a series is what each
call returns: a graph annotated by `compute_frc` holds 0.67 MiB at 2,438 edges, about 200 MiB for 300
windows, and the array of edge values that the kernel returns holds 0.019 MiB, about 6 MiB for the
series.

## Reproducing the figures

```shell
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_curvatures.py --sizes 64 128 --densities 0.05 0.1 0.2 0.3 \
    --windows 300 --repetitions 1 --max-seconds 4 --output results/benchmarks
```

The run takes several minutes on the laptop described above. It writes three files to the output
folder: `benchmark.csv` with one row per case, size and density, `environment.json` with the versions,
the platform and the arguments, and `benchmark.md` with the same results as tables. The graphs are
drawn from fixed seeds, so every run times the same graphs.

The figures on this page are the fastest call over two runs of all cases, with caps of 1.5 and 4
seconds per case, and a third run of the two Ollivier-Ricci cases with a cap of 10 seconds
(`--cases ollivier_pool ollivier_one_process --max-seconds 10`). Each run covered one size and
density at a time.

`--sizes`, `--densities`, `--windows` and `--cases` select other graphs and cases;
`python scripts/benchmark_curvatures.py --help` lists every option.
