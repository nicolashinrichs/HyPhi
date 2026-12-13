# Changelog

## 2.2.0

### Curvature values change

Two fixes change the curvature values HyPhi computes, so results from 2.2.0 will differ slightly
from those of 2.1.0 and earlier on the same data.

- **Ollivier-Ricci curvature now treats coupling as similarity.** GraphRicciCurvature reads an edge
  weight as a distance, so passing a coupling similarity such as PLV made stronger coupling read as
  farther apart. `get_orc` and `compute_orc` now map each weight to the distance `-log(w)` first
  (`metric="neglog"`, the new default). `metric="raw"` keeps the old behaviour.
- **Self-loops are dropped before curvature.** A PLV or other coupling matrix has ones on its
  diagonal, and `sliding_window_plv` and `build_graphs_from_matrices` used to keep them as
  self-loops, which entered every node's degree and strength. The builders now zero the diagonal,
  and the Forman and Ollivier-Ricci functions ignore any self-loop in a graph built elsewhere. The
  graph passed in is not modified.

### Lighter install

- The core install is now numpy, SciPy, NetworkX, pandas, Matplotlib, tqdm, GraphRicciCurvature,
  KDEpy, infomeasure and scikit-learn. The heavy parts are optional extras: `sim` (JAX, jitcdde,
  SymEngine, SymPy), `eeg` (MNE), `stats` (statsmodels), `parallel` (Ray), `knn` (PyNNDescent), and
  `all` for everything. `import hyphi` works without them.
- Install a tagged release with
  `pip install "hyphi @ git+https://github.com/nicolashinrichs/HyPhi@v2.2.0"`; see the README.
- NumPy 2 is supported: the test suite passes on NumPy 2.5 with HyPyP 0.6.2 installed in the same
  environment, so the two packages can share one notebook.
- scikit-learn is capped below 1.10, which removed an argument `hyphi.embeddings` uses.
- astropy and tomli, which no module imported, are no longer dependencies.

### New

- Ollivier-Ricci curvature runs on Windows. GraphRicciCurvature computes it in a `fork` process
  pool, which Windows lacks; HyPhi now runs it in one process there. Set `HYPHI_ORC_SERIAL=1` to
  use the one-process path on any platform; the values are identical.
- Tutorial: pseudo-pairs under a shared input, with `null_models.dyad_subject_swap`.
- `hyphi.simulation.interbrain_noise`: a two-brain simulator for inter-brain curvature under weak
  coupling, with density-matched thresholds (`proportional_threshold`, `bipartite_threshold`), the
  predicted noise share of a window, and `required_window_length`, the shortest window at which
  coupling rather than sampling noise drives the curvature.

### Metadata

- Version 2.2.0 in `pyproject.toml` and `CITATION.cff`. The README now links the concept DOI,
  10.5281/zenodo.18415663, which always resolves to the latest release.
