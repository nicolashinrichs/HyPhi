# Ricci-Flow Analysis

    Status:         work in progress

***

The script `hyphi.modeling.ricci_flow_analysis` computes Forman curvature and Ricci flow on the PLV graphs of
Kuramoto simulations. Run it from the project root.

## What The Script Does

For each time window:
1. Loads per-run Kuramoto phases (`*_kuramoto_phases.npy`) if available.
2. Simulates missing phase files using `hyphi.simulation.kuramoto_simulations`.
3. Builds PLV graphs using one of two modes:
   - `merge_signals_plv` (default): concatenate signals across runs first, then compute PLV, then build one merged graph.
   - `merge_graphs`: load per-run precomputed graph windows and disjoint-union them.
4. Computes Forman curvature (`compute_frc` from `hyphi.modeling.graph_curvatures`).
5. Runs iterative Forman-Ricci-flow updates.
6. Saves per-window numeric outputs and a final `summary.json`.

## Inputs

### Required (directly or via config)

- `--config` (default: `experiments/configs/CCORRconfig_001.toml`)
- Run IDs (`--runs`). Without `--runs` the script reads `num_kuramotos` from the config; the shipped
  config lists the entry `"avg"` there, which is not a run ID, so pass `--runs` with it.
- Phase location (`--phase-dir` or `kuramoto_loc` in config)
- Target windows (`--target-windows` or `kuramoto_time` in config)

### Data files

- Per-run phases (expected pattern by default):
  - `data/<run>_kuramoto_phases.npy`
- Optional precomputed per-run graph windows (for `merge_graphs` mode):
  - `data/connectome/<run>_connectome_kuramoto.pkl`
- Connectome file (optional, only if `--attach-connectome-weights`):
  - `data/connectivity_data.pkl`

## Outputs

Written under `--output-dir` (default: `results/ricci_flow_analysis`):

- `window_XX_forman_values.npy`
- `summary.json`

Optional outputs (if `--save-graphs`):
- `window_XX_aggregated_graph.pkl`
- `window_XX_forman_graph.pkl`
- `window_XX_ricci_flow_graph.pkl`

Optional visualization (if `--enable-visualization`):
- PNGs via `curvature_visualization.py`

## Core Functions

- `simulate_missing_phase_files`: generate missing phase trajectories with existing Kuramoto simulation code.
- `load_phase_windows` / `phase_windows_from_array`: normalize phase arrays into per-window matrices.
- `build_merged_plv_graph`: build merged PLV graph per window.
- `forman_ricci_flow`: iterative Forman-based Ricci-flow update loop.
- `main`: runs all steps.

## Performance Notes

The pipeline can be expensive for dense merged graphs.

Main speed controls:
- `--flow-iterations` (lower is faster)
- `--plv-threshold` (sparsifies PLV graph). This is an absolute threshold: which edges survive
  depends on the overall coupling level, so curvature on the sparsified graph carries that level.
  See [Gain invariance](gain-invariance.md).
- `--max-windows` (debug with fewer windows)
- keep visualization disabled (default)
- keep graph pickle saving disabled (default)

## Example Commands

The examples simulate the phases they need, which takes the `sim` extra (`pip install "hyphi[sim]"`),
and write them to the folder `data_8node`, which the first run creates.

### 1) One window, one run
```bash
uv run python -m hyphi.modeling.ricci_flow_analysis \
  --runs 1 \
  --phase-dir data_8node \
  --data-dir data_8node \
  --target-windows 1 \
  --flow-iterations 1
```

### 2) Full merged-signal analysis (24 windows)
```bash
uv run python -m hyphi.modeling.ricci_flow_analysis \
  --graph-construction merge_signals_plv \
  --runs 1 2 3 4 5 6 7 8 \
  --phase-dir data_8node \
  --data-dir data_8node \
  --target-windows 24 \
  --flow-iterations 10 \
  --plv-threshold 0.2
```

### 3) Force re-simulation of phases
```bash
uv run python -m hyphi.modeling.ricci_flow_analysis \
  --runs 1 2 3 4 5 6 7 8 \
  --phase-dir data_8node \
  --data-dir data_8node \
  --force-simulate-phases \
  --sim-n-osc 8 \
  --target-windows 24
```

If visualization is enabled, ensure plotting dependencies used by `curvature_visualization.py` are installed.
