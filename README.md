<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.png">
    <img src="docs/assets/banner-light.png" width="100%" alt="HyPhi(Φ) tracks the curvature of two-person coupling graphs and the entropy of its distribution over time; beside the name run two seconds of simulated signals of two people, four channels each.">
  </picture>
</p>

![Last commit](https://img.shields.io/github/last-commit/nicolashinrichs/HyPhi)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18415663.svg)](https://doi.org/10.5281/zenodo.18415663)
[![PyPI](https://img.shields.io/pypi/v/hyphi)](https://pypi.org/project/hyphi/)
[![🚀 scilaunch](https://img.shields.io/badge/based%20on-🚀%20scilaunch-salmon "🚀")](https://shescher.github.io/scilaunch/)

A Python package for hyperscanning data analysis by tracking inter-brain network curvature and its entropy distribution.
For each time window, `HyPhi` builds the coupling graph of two people, computes a discrete Ricci curvature (Forman-Ricci, augmented Forman-Ricci or Ollivier-Ricci) on every edge, and follows the distribution of these curvatures and its entropy over time.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/overview-dark.png">
    <img src="docs/assets/overview-light.png" width="100%" alt="Two rings of eight nodes joined by nine red edges, a histogram of the edge curvatures, and an entropy curve that steps up at 20 seconds, when three channels of each simulated person start to carry the rhythm of the other person.">
  </picture>
</p>

<sub>Two simulated people with eight channels each; from 20 s on (dashed line), three channels of each person also
carry the rhythm of the other person.
**a**, Coupling graph of the 8-s window centred at 30 s. Edges are the channel pairs with a phase-locking value of at
least 0.5, coloured by augmented Forman-Ricci curvature in steps of 2, negative red and positive blue; values beyond
±11 take the end colours.
**b**, Distribution of these curvatures (bars, one per colour step) and of those of the window centred at 10 s
(outline).
**c**, Entropy of the distribution in each window. Circles mark the two windows, and the band the windows that contain
the onset; there the entropy starts to rise before the first inter-brain edge appears (window centred at 21 s).
The size and the direction of the change are those of this example.</sub>

## How it works

<table>
  <tr>
    <td width="50%" valign="top">
      <p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/step-1-graph-dark.webp"><img src="docs/assets/step-1-graph-light.webp" width="100%" alt="A window slides along a 40-second recording, and edges appear between the two rings of nodes once its centre has passed 20 seconds."></picture></p>
      <p><b>1. A coupling graph for each time window.</b> Static or time-resolved graphs are constructed from simulations or empirical connectivity measures. Each graph holds within-brain and inter-brain edges.</p>
    </td>
    <td width="50%" valign="top">
      <p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/step-2-curvature-dark.webp"><img src="docs/assets/step-2-curvature-light.webp" width="100%" alt="The same graphs with every edge coloured by its curvature, blue for the edges within a brain and red for the inter-brain edges."></picture></p>
      <p><b>2. Curvature on every edge.</b> Edge-wise Ricci curvature (Forman-Ricci, augmented Forman-Ricci or Ollivier-Ricci) is computed on each network, read as an undirected graph with positive weights. It describes how a connection sits within its neighborhood: whether it bridges sparsely connected regions or lies inside a densely connected one.</p>
    </td>
  </tr>
</table>
<table>
  <tr>
    <td width="50%" valign="top">
      <p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/step-3-distribution-dark.webp"><img src="docs/assets/step-3-distribution-light.webp" width="100%" alt="A histogram of the edge curvatures: a single bar while the window lies before 20 seconds, several bars afterwards, a red one among them for the inter-brain edges."></picture></p>
      <p><b>3. The distribution of the curvatures.</b> The edge curvatures of each graph are read as one distribution, drawn here as a histogram. Its entropy is estimated with a nearest-neighbour estimator by default; kernel-density and histogram estimators are available.</p>
    </td>
    <td width="50%" valign="top">
      <p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/step-4-entropy-dark.webp"><img src="docs/assets/step-4-entropy-light.webp" width="100%" alt="The entropy of the curvature distribution drawn window by window, stepping up just after the dashed line at 20 seconds."></picture></p>
      <p><b>4. Its entropy over time.</b> Entropy and quantiles of curvature distributions are used to detect regime shifts and phase transitions. This entropy summarizes the distribution of edge curvatures in one graph; it is not an information rate of the underlying signals.</p>
    </td>
  </tr>
</table>

<p align="center"><sub>The illustrations use simulated signals of two people (seed 0), the recording of the example below, and are drawn by <a href="scripts/readme_assets.py">scripts/readme_assets.py</a>.</sub></p>

## Scientific Motivation

`HyPhi` is a geometric alternative to synchrony-based hyperscanning analysis.
Synchrony metrics reduce a network to a few values and often miss topological transitions.
HyPhi treats inter-brain coupling as a geometric object that changes over time.
The distribution of curvature over time can show coupling and decoupling that a single synchrony value does not show.

The curvature describes an undirected graph with positive weights, not directed flow or causal feedback; see [Geometry and information](docs/geometry-and-information.md).

The [front page of the documentation](docs/index.md#workflow) draws the pipeline end to end as a flowchart and
lists what it includes.

## Install the `hyphi` package

The core install covers graph construction, Forman and Ollivier-Ricci curvature, the entropies and
plotting, and is light enough for a laptop. Install it from PyPI (Python 3.11 or newer):

```shell
pip install hyphi
```

Heavier parts are optional extras; add the ones you need, or `all` for everything:

| extra | adds | for |
|---|---|---|
| `sim` | JAX, jitcdde, SymEngine, SymPy | the Kuramoto simulations |
| `eeg` | MNE | reading EEG, MEG and fNIRS files |
| `stats` | statsmodels | mixed-effects tests and power analysis in `hyphi.stats` |
| `parallel` | Ray | parallel entropy computation |
| `knn` | PyNNDescent | approximate nearest-neighbour graphs |
| `viz`, `fmri` | Plotly and seaborn; nilearn and nibabel | interactive figures; fMRI input |

```shell
pip install "hyphi[sim,stats]"
```

From a clone, `uv` installs the exact locked versions:

```shell
uv sync [--extra all] [--extra develop] [--extra notebook]
```

`uv.lock` pins every dependency, so `uv sync` installs the same versions on every machine. The development
and notebook extras and the `Makefile` targets are described in [CONTRIBUTING.md](CONTRIBUTING.md).

## Example

A first run, on simulated signals of two people. Each person has a rhythm of their own, and from
20 s on three channels of each person also carry the rhythm of the other person, at half the
strength of their own:

```python
import numpy as np
from scipy.signal import butter, sosfiltfilt

from hyphi.modeling import compute_afrc_vec, vec_entropy
from hyphi.preprocessing import epochs_to_plv_graphs
from hyphi.viz import plot_curvature_entropy

rng = np.random.default_rng(0)
sfreq, n_ch, n_t = 250, 8, 250 * 40  # two people, 8 channels each, 40 s
t = np.arange(n_t) / sfreq  # (10000,), in seconds
own = rng.standard_normal((2, n_t))  # (2, 10000), each person's own rhythm
signals = rng.standard_normal((2 * n_ch, n_t)) + 3 * np.repeat(own, n_ch, axis=0)  # (16, 10000): A, then B
signals[[0, 1, 7]] += 1.5 * own[1] * (t >= 20)  # from 20 s on, three channels of A also carry B's rhythm
signals[[8, 9, 15]] += 1.5 * own[0] * (t >= 20)  # and three channels of B carry A's, both at half strength
band = butter(4, [8, 12], btype="band", fs=sfreq, output="sos")
alpha = sosfiltfilt(band, signals, axis=1)  # (16, 10000), the 8 to 12 Hz band

graphs = epochs_to_plv_graphs(alpha, win_size=8 * sfreq, win_stride=sfreq)  # 33 graphs, one per 8-s window
for graph in graphs:  # keep the channel pairs with a phase-locking value of at least 0.5
    graph.remove_edges_from([(u, v) for u, v, plv in graph.edges(data="weight") if plv < 0.5])
entropy = vec_entropy(compute_afrc_vec(graphs))  # (33,), curvature entropy of each window
seconds = 4 + np.arange(33)  # (33,), the centre of each window
plot_curvature_entropy(entropy, x=seconds, xlabel="time (s)", onset=20).savefig("entropy.png")
```

Each graph has 16 nodes. Its edges are the channel pairs that pass the cut, within a brain and
between the brains. The example saves this figure:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/example-dark.png">
    <img src="docs/assets/example-light.png" width="60%" alt="The curvature entropy of the example in its 33 windows, low up to the dashed line at 20 seconds and higher after it.">
  </picture>
</p>

The entropy steps up at the window centred at 21 s, the first in which inter-brain edges pass the cut.
The dark variant of the figure comes from `plot_curvature_entropy(..., theme="dark")`.

## Verification

The curvature and entropy functions are checked against values derived by hand, against reference
implementations ([`code/tests/reference`](code/tests/reference)) and for their documented behaviour
under a gain and under relabelling. Some of the checks:

| What is verified | On what | Test file |
|---|---|---|
| Forman-Ricci curvature equals closed forms | K5, C10, a star: `4 - deg(u) - deg(v)`; a weighted triangle in three forms | `test_known_answers.py`, `test_curvatures.py`, `test_backends.py` |
| Ollivier-Ricci curvature equals closed forms | K_n with equal weights: `1 - abs(alpha - (1 - alpha) / (n - 1))`; a weighted K12; C10 | `test_known_answers.py` |
| Forman-Ricci curvature equals the reference on every edge, to 1e-12 | 32 seeded graphs, 17 entry points | `test_reference_forman.py` |
| Ollivier-Ricci curvature equals the reference on every edge, to 1e-9 | 4 seeded graphs, 3 length maps, 4 settings of the masses | `test_reference_ollivier.py` |
| Entropy estimators recover known entropies | N(0, 1) and U(0, 1) within 0.1; three equiprobable integers within 0.03 of `ln 3` | `test_known_answers.py` |
| A common gain leaves the invariant read-outs unchanged and changes the others as documented | gains 0.05, 0.5, 3, 40 | `test_gain_invariance.py`, `test_reference_invariances.py` |

The full table is on the [Verification](docs/verification.md) page. From a clone, the tests run with

```shell
uv run --extra develop pytest code/tests/test_known_answers.py code/tests/test_reference_*.py \
  code/tests/test_gain_invariance.py code/tests/test_backends.py code/tests/test_curvatures.py \
  code/tests/test_entropies.py code/tests/test_orc_neglog.py code/tests/test_orc_serial.py code/tests/test_self_loops.py
```

The same page lists the [departures](docs/verification.md#departures) from a definition that tests
record as expected failures.

## How it relates to MNE, HyPyP and GraphRicciCurvature

- MNE reads and cleans the recordings: `hyphi.meg.load_fif` and `hyphi.fnirs.load_snirf` call its
  readers and `hyphi.fnirs.to_haemoglobin` its fNIRS steps.
- HyPyP measures how much synchrony there is. HyPhi does not import it: it takes cleaned,
  band-limited signals (an MNE `Raw` or `Epochs`, or any object with `get_data`) or connectivity
  matrices computed elsewhere, and adds how that synchrony is distributed across the inter-brain
  network and how its complexity changes over time.
- GraphRicciCurvature computes the curvatures named under Citation; HyPhi sets the edge lengths
  for Ollivier-Ricci curvature and adds area faces, which make augmented Forman-Ricci curvature
  invariant to a common gain.

## Data, tutorials and documentation

The repository is split into the following main directories, each with a dedicated `README.md`:

- [`code`](code/README.md): source folder of the Python toolbox `hyphi`.
- [`data`](data/README.md): a structural connectome and simulated connectivity graphs, below 100 MB.
- [`experiments`](experiments/README.md): worked examples of the HyPhi workflow.
- [`tutorials`](tutorials/README.md): tutorials, among them a step-by-step example of Forman-Ricci curvature analysis. From a clone of the repository, the quickstart notebook opens with `make tutorial` (this needs `uv` and `make`).

`python -m hyphi.main` (or `make pipeline`) runs the workflow on a demo connectivity series.
What each directory holds is listed on the [front page of the documentation](docs/index.md#project-structure).

Further reading: [choosing a curvature](docs/choosing-a-curvature.md), [gain invariance](docs/gain-invariance.md), [geometry and information](docs/geometry-and-information.md), [Ricci Flow](docs/ricci-flow.md), [pseudo-pairs with `hyphi.null_models`](docs/tutorials/pseudo-pairs.md), [acceleration](docs/acceleration.md) and [benchmarks](docs/benchmarks.md).

## Relevant publications

Benchmarks and applications of parts of this toolkit:

- **Hinrichs, N., Guzmán, N., & Weber, M. (2025).**
  [*On a Geometry of Interbrain Networks.*](https://openreview.net/pdf?id=ouNpUPdUzH)
  NeurIPS 2025 Workshop on Symmetry and Geometry in Neural Representations (NeurReps).

- **Hinrichs, N. (2025; version 2, 2026).**
  [*Detecting Phase Transitions in EEG Hyperscanning Networks Using Geometric Markers.*](https://osf.io/preprints/osf/abx8u)
  OSF Preprints.

- **Hinrichs, N., Albarracin, M., Bolis, D., Jiang, Y., Christov-Moore, L., & Schilbach, L. (2025).**
  [*Geometric Hyperscanning under Active Inference.*](https://doi.org/10.48550/arXiv.2506.08599)
  6th International Workshop on Active Inference (IWAI 2025).

## Citation

If you use this software, please cite:

Nicolás Hinrichs, Noah Guzmán, Simon M. Hofmann & Nahid Torbati (2027).
*HyPhi(Φ): A toolkit for detecting phase transitions in inter-brain networks* (v2.4.0). Zenodo.
https://doi.org/10.5281/zenodo.18415663

To cite the software in general rather than a specific release, use the concept DOI, which always
resolves to the latest version: https://doi.org/10.5281/zenodo.18415663

Machine-readable metadata is in `CITATION.cff`. Citing this work in academic use is appreciated but
not required; the licence does not condition use on it.

HyPhi computes Ollivier-Ricci curvature, 1d Forman-Ricci curvature and augmented Forman-Ricci
curvature with unit faces with [GraphRicciCurvature](https://github.com/saibalmars/GraphRicciCurvature)
(Apache-2.0), and the graphs of `hyphi.viz` and of the figures above are drawn after the figures of
that library: curved edges under outlined nodes, and curvature as edge colour from red (negative)
to blue (positive). Its authors ask for a citation of:

- Ni, C.-C., Lin, Y.-Y., Luo, F., & Gao, J. (2019). Community detection on networks with Ricci flow.
  *Scientific Reports* 9, 9984. https://doi.org/10.1038/s41598-019-46380-9

The papers behind its Ollivier-Ricci and Forman-Ricci curvature are listed under
[Choosing a curvature](docs/choosing-a-curvature.md#references).

## Contributors/Collaborators

- Nicolás Hinrichs, lead author
- Noah Guzmán, co-author
- Simon M. Hofmann, package scaffolding and config framework
- Nahid Torbati, flow module
- Felipe Engelberger, native extension, null models, and the fMRI, fNIRS and MEG modules

See `CITATION.cff` for the citation metadata.

## Licensing

This repository is released under the BSD-3-Clause license.
See `LICENSE` for details. The packages it depends on keep their own licences.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, code style, and the PR workflow.

## Contact

For questions, issues, or collaboration inquiries, contact:
Nicolás Hinrichs
[hinrichsn@cbs.mpg.de](mailto:hinrichsn@cbs.mpg.de)

***

*Based on the [🚀 scilaunch](https://shescher.github.io/scilaunch/ "🚀") project structure.*
