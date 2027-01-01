# `HyPhi` tutorials

Tutorials for the HyPhi pipeline.

---

## 01_quickstart.py

The file [01_quickstart.py](01_quickstart.py) is a [marimo](https://marimo.io) notebook that runs the HyPhi workflow on the eight shipped Kuramoto connectome simulations: config, adjacency loading, Forman-Ricci curvature, entropy estimation, and a network plot. Run it with `make tutorial`.

## 02_dual_eeg_pipeline.md

The file [02_dual_eeg_pipeline.md](02_dual_eeg_pipeline.md) provides a tutorial for the end-to-end pipeline for empirical dual-EEG studies.

---

## HyPhi_FRC_examples.md

The file [HyPhi_FRC_examples.md](HyPhi_FRC_examples.md) provides a step-by-step tutorial focused on Forman-Ricci curvature analysis in hyperscanning networks.

It demonstrates:

- Loading connectivity matrices
- Constructing inter-brain networks
- Computing Forman-Ricci curvature
- Interpreting curvature dynamics over time

The scripts in [experiments](../experiments) apply the same functions to simulated and recorded data.
