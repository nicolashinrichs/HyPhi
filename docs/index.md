# HyPhi(Φ)

A Python package for hyperscanning data analysis by tracking inter-brain network curvature
and its entropy distribution.

![Two rings of eight nodes joined by nine red edges, a histogram of the edge curvatures, and an entropy curve that steps up at 20 seconds, when three channels of each simulated person start to carry the rhythm of the other person.](assets/overview-light.png)

Two simulated people with eight channels each; from 20 s on (dashed line), three channels of each
person also carry the rhythm of the other person. **a**, Coupling graph of the 8-s window centred at
30 s. Edges are the channel pairs with a phase-locking value of at least 0.5, coloured by augmented
Forman-Ricci curvature in steps of 2, negative red and positive blue; values beyond ±11 take the end
colours. **b**, Distribution of these curvatures (bars, one per colour step) and of those of the
window centred at 10 s (outline). **c**, Entropy of the distribution in each window. Circles mark the
two windows, and the band the windows that contain the onset; there the entropy starts to rise
before the first inter-brain edge appears (window centred at 21 s). The size and the direction of the
change are those of this example.

The three panels are `plot_dyadic_graph`, `plot_curvature_distribution` and `plot_curvature_entropy`
of [`hyphi.viz`](api/viz.md), called by `scripts/readme_assets.py` on the recording of the README
example.

## Quick links

- [Quickstart tutorial](tutorials/quickstart.md)
- [Forman-Ricci examples](tutorials/frc-examples.md)
- [Choosing a curvature](choosing-a-curvature.md)
- [Geometry and information](geometry-and-information.md)
- [Benchmarks](benchmarks.md)
- [Verification](verification.md)
- [API reference](api/modeling.md)
- [Contributing](contributing.md)

## Install

```shell
pip install hyphi
```

Optional extras: `sim`, `eeg`, `stats`, `parallel`, `knn`, `viz`, `fmri` (for example
`pip install "hyphi[sim,stats]"`). From a clone, `uv sync --extra develop --extra notebook` installs the
locked versions with the development tools.

For an end-to-end overview see the project [README on GitHub](https://github.com/nicolashinrichs/HyPhi/).

## Two levels of the interface

The functions of the first level take one graph and return values for it: the curvature on
each edge, an entropy or quantiles. Those of the second level take signals or a series of matrices or
graphs and return one result per window.

| level | takes | functions |
|---|---|---|
| one graph | a graph | [`compute_frc`](api/modeling.md), [`compute_afrc`](api/modeling.md), [`compute_orc`](api/modeling.md), [`extract_curvatures`](api/modeling.md), the `entropy_*` estimators and [`get_quantiles`](api/modeling.md) of `hyphi.modeling`; [`forman_curvature`](api/backends.md) of `hyphi.backends` |
| a series | signals, a series of matrices or a series of graphs | [`epochs_to_plv_graphs`](api/preprocessing.md) of `hyphi.preprocessing`; [`sliding_window_plv`](api/modeling.md), [`build_graphs_from_matrices`](api/modeling.md), [`compute_frc_vec`](api/modeling.md), [`compute_afrc_vec`](api/modeling.md), [`compute_orc_vec`](api/modeling.md), [`vec_entropy`](api/modeling.md) and [`vec_quantiles`](api/modeling.md) of `hyphi.modeling`; [`forman_curvature`](api/backends.md) of `hyphi.backends`, which also takes a list of graphs |

## Workflow

The pipeline drawn end to end, with HyPyP and MNE as the upstream synchrony layer that HyPhi
sits downstream of:

```mermaid
flowchart LR
    subgraph upstream["Upstream synchrony (HyPyP / MNE)"]
        direction TB
        MOD["Modalities<br/>EEG, MEG, fNIRS, fMRI"] --> PRE["Preprocessing<br/>filtering, ICA,<br/>artifact rejection"]
    end
    SIM["Simulation ground truth<br/>Kuramoto, Watts-Strogatz"]
    PRE --> CONN["Connectivity matrix<br/>PLV, wPLI, correlation,<br/>CCORR"]
    SIM --> CONN
    CONN --> WIN["Sliding-window graphs<br/>windows x nodes x nodes"]
    WIN --> CURV["Discrete Ricci curvature<br/>FRC, AFRC, ORC"]
    CURV --> DIST["Curvature<br/>distribution"]
    DIST --> ENT["Entropy and<br/>quantiles"]
    ENT --> PT["Phase-transition<br/>detection"]
```

Recordings (EEG, MEG, fNIRS, fMRI) are preprocessed upstream (filtering, ICA, artifact rejection).
HyPhi takes the cleaned signals, or connectivity matrices computed elsewhere (PLV, wPLI,
correlation, CCORR), and builds one graph per sliding window; simulations with a known ground truth
(Kuramoto, Watts-Strogatz) enter at the same point.

The pipeline includes:

- A ground-truth simulation framework based on coupled Kuramoto oscillators
- Empirical dual-EEG analysis
- Comparison between Forman-Ricci and Augmented Forman-Ricci curvature metrics
- Ollivier-Ricci curvature by optimal transport, with edge length `1 / w` by default since 2.3.0
- Sliding-window dynamic network construction
- Phase transition detection using curvature distributions, entropy, and quantiles

## Project structure

The repository is split into the following main directories, each with a dedicated `README.md`:

### `code`

Source folder of the Python toolbox `hyphi`.

- Network simulations
- Ricci curvature computation
- [Ricci Flow](ricci-flow.md)
- Density estimation
- Entropy and quantile analysis

More in the corresponding [`code/README.md`](https://github.com/nicolashinrichs/HyPhi/blob/master/code/README.md).

### `data`

A structural connectome and simulated connectivity graphs, below 100 MB.

More in the corresponding [`data/README.md`](https://github.com/nicolashinrichs/HyPhi/blob/master/data/README.md).

### `experiments`

Worked examples of the HyPhi workflow. The `hyper_ccorr_*` scripts and their plotting companions read circular-correlation matrices that are not distributed with the repository.

More in the corresponding [`experiments/README.md`](https://github.com/nicolashinrichs/HyPhi/blob/master/experiments/README.md).

### `tutorials`

Tutorials, among them a step-by-step example of Forman-Ricci curvature analysis.

From a clone of the repository, the quickstart notebook opens with (this needs `uv` and `make`):

```shell
make tutorial
```

Further reading: [gain invariance](gain-invariance.md), [geometry and information](geometry-and-information.md), [pseudo-pairs with `hyphi.null_models`](tutorials/pseudo-pairs.md) and [acceleration](acceleration.md).

More in the corresponding [`tutorials/README.md`](https://github.com/nicolashinrichs/HyPhi/blob/master/tutorials/README.md).
