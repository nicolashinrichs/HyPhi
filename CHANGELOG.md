# Changelog

Releases before 2.2.0 (1.0.0, 1.1.0 and 2.1.0) have no entry here; see the
[GitHub releases page](https://github.com/nicolashinrichs/HyPhi/releases).

## 2.4.0 (2027-01-01)

The curvature, entropy and null-model functions return the same values as in 2.3.1. The figures of
`hyphi.viz` look different, some calls that failed with an unclear error now work or say what is
wrong, and the README and the documentation are rewritten.

### Figures change

The figures of `hyphi.viz` have a new look and one colour convention. No computed value changes.

- Negative curvature is red and positive curvature blue. `hyphi.viz.CURVATURE_CMAP` was the name of
  Matplotlib's `coolwarm` map, in which positive values are red; it is now a colormap object that runs
  from red (negative) over the text colour at 0 to blue (positive), as in GraphRicciCurvature's figures
  and the Ollivier-Ricci plots of `hyphi.visualization`. `plot_curvature_network` and
  `plot_curvature_network_layouts` of `hyphi.visualization` now default to `coolwarm_r`, which gives
  them the same direction.
- `plot_dyadic_graph` draws each brain as a ring of nodes, where it was a column, with curved edges and
  a small colour key in place of the colorbar. The layout depends on the number of nodes only, so the
  graphs of successive windows line up. The colour limits sit at the 0.9 quantile of the curvature
  magnitudes, where they sat at the maximum; pass `norm=curvature_norm(values)` for limits at the
  maximum. `node_size` follows the number of nodes by default (it was 120), edges without the curvature
  attribute are grey beside coloured ones, the nodes have new colours (`PERSON_COLORS`), and a new
  figure is 6 by 3.5 inches (it was 6 by 8).
- `plot_dyadic_graph`, `plot_curvature_entropy` and `animate_curvature_entropy` no longer set a title.
  `plot_node_topography` keeps its `title` argument, which is now empty by default; it outlines the
  nodes, shows the colour key in place of the colorbar and, with `diverging=True`, puts the limits at
  the 0.9 quantile of the magnitudes.
- `plot_curvature_entropy` and `animate_curvature_entropy` draw the series in the colour of the text,
  where they used the first colour of Matplotlib's cycle.
- A figure that one of these functions creates has the settings of `rc_params`: Arial or the next
  installed family of its list, no top and right axis line, and a constrained layout. An axes that is
  passed in keeps its own settings; pass `theme="dark"` with a dark one.

### Errors and warnings change

- `compute_frc` raises a `ValueError` for a `method` other than `"1d"` and `"augmented"`. It returned
  the graph without curvature before.
- The entropy estimators warn (`RuntimeWarning`) when a curvature value is NaN or infinite. They still
  return 0.0 for such a graph.
- `sliding_window_plv` raises a `ValueError` for a window length or a stride below 1. A window length of
  0 gave graphs with NaN weights before, and a negative stride gave no graph.
- A wrong input raises a `ValueError` that names the cause in `compute_frc` (a zero weight, or weights
  of both signs), `build_sliding_window_graphs` (an array that is neither 2-D nor 3-D),
  `build_graphs_from_matrices` (one matrix in place of a sequence), and `phase_randomize` and
  `circular_time_shift` (more than two dimensions).
- `extract_curvatures` names the edge attributes that a graph carries when the requested one is
  missing, and `build_kuramoto_paths` and `build_prebase_paths` of `hyphi.io_brainhack` name the folder
  in which a file is missing.
- When an optional dependency is missing, the error names the extra that brings it, for example
  `pip install 'hyphi[eeg]'`.

### New

- Every plotting function of `hyphi.viz` takes `theme="light"` (the default) or `theme="dark"`, for a
  white or a dark page. `THEMES`, `PERSON_COLORS`, `curvature_cmap(theme)` and
  `rc_params(theme, font_size)` give the colours and the Matplotlib settings of a theme.
- `plot_curvature_distribution` draws the histogram of the edge curvatures of one graph, each bar in
  the colour of its curvature, and can outline the distribution of a second graph.
- `curvature_norm` takes `quantile`, for limits at a quantile of the magnitudes.
- `plot_dyadic_graph` takes `norm` (one colour scale for several figures), `edge_width` and `key`.
  `plot_curvature_entropy` takes `xlabel`, `onset` (a dashed line at a known change) and `mark`
  (open circles on single windows); `animate_curvature_entropy` takes `xlabel`.
- `run_pipeline` builds the graphs of one window at a time, so a long series needs about half the
  memory. The `environment.json` of the command line also records the versions of the libraries that
  can change a value.
- `sliding_window_plv`, `build_sliding_window_graphs`, `phase_randomize` and `circular_time_shift` take
  nested lists as well as arrays.
- `scripts/benchmark_curvatures.py` measures the time and memory of the curvatures, the entropy
  estimators and the graph null models. `scripts/readme_assets.py` (`make assets`) draws the images of
  the README.

### Fixes

- `compute_frc` with `method="1d"` and `compute_afrc` with `face_weight="unit"` failed on nodes that
  are not numbers, such as `"Fz"`. They now return the same values as with numbers.
- `compute_orc` and `get_orc` return a copy of a graph that has no edge, where they raised an error.
- `compute_orc` with `metric="raw"` raises a `ValueError` for a negative weight, where the computation
  could run without end.
- Ollivier-Ricci calls from several threads run one after another. GraphRicciCurvature keeps its state
  in module globals, so two overlapping calls could return wrong values.
- `import hyphi` leaves the settings of Matplotlib as they were. networkit, which GraphRicciCurvature
  imports, sets a seaborn style where seaborn is installed (the `viz` extra), so every later figure of
  the session had grid lines.
- `visualize_graph_with_curvature` and `visualize_graph_partitions_colors` raised an error with current
  Matplotlib versions and work again.
- NumPy is capped below 2.6. numba, which infomeasure needs, has no release for NumPy 2.6, and `uv`
  then installed a beta version of numba with which reading FIF files fails.

### Documentation

- New guides: choosing a curvature, geometry and information, benchmarks and verification. New API
  pages: `backends`, `embeddings`, `fmri`, `fnirs`, `meg`, `preprocessing` and `viz`.
- The README opens with a figure of the method, explains the four steps of the analysis and has a first
  example. It names Ollivier-Ricci curvature beside Forman-Ricci and augmented Forman-Ricci curvature,
  lists some of the checks of the tests and says how HyPhi relates to MNE, HyPyP and
  GraphRicciCurvature. The flowchart moved to the front page of the documentation, and the notes on
  development installs to `CONTRIBUTING.md`.
- Corrected descriptions: `phase_randomize` draws new phases for every channel (Theiler et al. 1992), so
  it also removes the coupling within a brain; the von Neumann entropy is that of the Laplacian divided
  by its trace; `compute_orc` divides the transport cost by the length of the edge itself.
  `docs/gain-invariance.md` says what Ollivier-Ricci curvature reads on a complete graph.
- The acceleration page, the documents of the native extension, and many docstrings and comments are
  shorter. Old commented-out code in `experiments/scripts/hyper_ccor_ragg_frc.py` is gone, and the report of
  `hierarchical_stats_runner.py` has shorter texts.
- The documents of the native extension said that its Metal version had not been run. It agrees with NumPy
  to float32 precision on an Apple M1 Pro. The CUDA version has not been run yet.

### Tests

- New tests compare the curvatures, the entropy estimators and the null models with closed forms and
  with reference implementations written from the published formulas (`code/tests/reference`). The code
  shown in the README, in two tutorials and in the guide on choosing a curvature is run as well.

### Development

- `make ci` runs the format, lint, type and test steps of the CI workflow. CI also runs the
  Ollivier-Ricci tests on the one-process path.
- The release workflow points the image paths and the links of the README at the files of the release
  tag, so that both work on PyPI.
- The patterns of `bumpver` match again and cover the citation in the README and `CITATION.cff`.

### Metadata

- Version 2.4.0 in `pyproject.toml`, `CITATION.cff` and `uv.lock`, and the current e-mail address of the
  first author in the first two.

## 2.3.1 (2026-12-16)

Metadata only; the code is identical to 2.3.0.

- `CITATION.cff` no longer lists HyPhi's own Zenodo DOIs under `identifiers`. Zenodo could not publish 2.2.0 and 2.3.0 from the GitHub releases, and the self-referencing entries are the likely cause. The concept DOI stays in the `doi` field.

## 2.3.0 (2026-12-14)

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

## 2.2.0 (2026-12-13)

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
