# Changelog

## 2.3.1

Metadata only; the code is identical to 2.3.0.

- `CITATION.cff` no longer lists HyPhi's own Zenodo DOIs under `identifiers`. Zenodo could not publish 2.2.0 and 2.3.0 from the GitHub releases, and the self-referencing entries are the likely cause. The concept DOI stays in the `doi` field.

## 2.3.0

### Curvature values change

The defaults of Ollivier-Ricci and augmented Forman-Ricci curvature change, so their values from
2.3.0 differ from those of 2.2.0 on weighted graphs. 1d Forman-Ricci curvature is unchanged. Both
new defaults make the curvature invariant to a uniform gain, that is to multiplying every edge weight
by the same factor; see the new page `docs/gain-invariance.md` for which read-outs are invariant and
under which settings.

- **Ollivier-Ricci: edge length `1 / w`.** `compute_orc`, `compute_orc_vec`, `get_orc` and
  `get_orc_vec` now map a coupling weight `w` to the transport length `1 / w` (`metric="inverse"`,
  the new default), so stronger coupling is still shorter. With the default uniform walk masses
  (`exp_power=0`) the curvature is then invariant to a uniform gain. For the 2.2.0 values pass
  `metric="neglog"` (length `-log(w)`); `metric="raw"` remains available. `metric="inverse"`
  raises a `ValueError` for a zero, negative or non-finite weight. The `*_vec` functions now take
  `metric` too.
- **Augmented Forman-Ricci: area faces.** A triangle now has weight `(w_a w_b w_c)^(2/3)`
  (`face_weight="area"`, the new default), which makes augmented Forman-Ricci curvature invariant
  to a uniform gain with unit node weights. For the 2.2.0 values, which use GraphRicciCurvature's
  unit faces, pass `face_weight="unit"`. The option applies everywhere augmented Forman is
  computed: `compute_afrc`, `compute_afrc_vec`, `compute_frc` and `compute_frc_vec` with
  `method="augmented"`, `hyphi.backends.forman_curvature` and `map_curvature_series`, the `"afrc"`
  option of `curvature_entropy_matrix`, `modeling.curvatures.compute_forman_curvature`,
  `forman_ricci_flow` (and `--face-weight` of `ricci_flow_analysis`), and
  `simulation.interbrain_noise.augmented_forman`, which now shares the NumPy backend kernel. On
  binary graphs (all weights 1) area and unit faces give identical values, equal to
  GraphRicciCurvature's.
- Area faces need unit node weights and strictly positive edge weights; a graph with other node
  weights raises a `ValueError` (use `face_weight="unit"` for it). The reference backend
  (`backend="networkx"`) computes unit faces only and falls back to the NumPy backend for area
  faces.

- **Curvature entropies change slightly.** The entropy estimators break ties with a small jitter
  seeded from the data. The seed, the tie spacing and the jitter now come from the curvature values
  rounded to 9 decimals (the seed came from the exact bytes before), so last-digit rounding
  differences, such as those a uniform gain leaves in gain-invariant curvatures, give exactly the
  same entropy. Entropy values therefore differ slightly from 2.2.0. The Kozachenko-Leonenko
  estimator (`kozachenko`) also no longer adds infomeasure's own unseeded noise of `1e-10`, so it
  returns the same value on every run.

### Fixes

- **Ollivier-Ricci on binary graphs.** In 2.2.0, `metric="neglog"` turned a weight of 1 into a
  length of `1e-9`, below GraphRicciCurvature's cut-off of `1e-7`, so every such edge silently got
  curvature 0 (for example every edge of a graph with all weights 1). The `-log` length is now
  floored at `1e-6`, so weights of 1 or more give a proper curvature. An edge without a weight
  attribute now counts as weight 1 under `metric="neglog"` (it counted as `1e-6` before).
- **Ollivier-Ricci in one process.** On the one-process path (Windows, or `HYPHI_ORC_SERIAL=1`),
  GraphRicciCurvature's per-node caches carried over from one graph to the next, so the second and
  later graphs of a session could get wrong values, or an `IndexError`. HyPhi now clears them for
  each graph.

### Documentation

- New page: gain invariance. Notes in the docstrings of the curvature functions,
  `prune_graph_by_weight`, `build_sliding_window_graphs` and `eigen_in_time`, in the dual-EEG
  tutorial and in the Ricci-flow guide: complete graphs and proportional thresholds keep the edge
  set independent of a uniform gain, absolute thresholds (`prune_graph_by_weight`,
  `--plv-threshold`) do not, and Laplacian read-outs (Fiedler value, eigengap) scale with the gain.
- The README shows `pip install hyphi`.

### Metadata

- Version 2.3.0 in `pyproject.toml` and `CITATION.cff`.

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
  coupling drives the curvature.

### Metadata

- Version 2.2.0 in `pyproject.toml` and `CITATION.cff`. The README now links the concept DOI,
  10.5281/zenodo.18415663, which always resolves to the latest release.
