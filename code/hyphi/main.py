"""
The HyPhi pipeline as one command.

A series of connectivity matrices becomes a series of graphs with Forman-Ricci curvature, and the
curvature distribution of each graph is summarised by its entropy and quantiles.

Run it with ``python -m hyphi.main`` (or ``make pipeline``). Without input it uses a demo series from a
Watts-Strogatz sweep; ``--input`` takes a ``.npy`` array of shape ``(windows, nodes, nodes)``.
"""

# %% Import
from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from hyphi.analyses import build_sliding_window_graphs, compute_entropy, compute_windowed_curvatures
from hyphi.modeling.entropies import DEFAULT_ENTROPY_METHOD, get_estimator, vec_quantiles
from hyphi.simulation.graph_simulations import gen_weighted_sw

_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
# Libraries whose version can change a curvature or entropy value.
_RECORDED_PACKAGES = ("numpy", "scipy", "networkx", "GraphRicciCurvature", "POT", "networkit", "infomeasure", "KDEpy")
_VALID_CURVATURE_METHODS = ("1d", "augmented")  # Forman-Ricci variants compute_frc accepts
_WS_DEGREE = 4  # Watts-Strogatz ring degree for the demo connectivity
_MATRIX_NDIM = 2  # a single (nodes, nodes) connectivity matrix
_SERIES_NDIM = 3  # a (windows, nodes, nodes) connectivity series


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def demo_connectivity(n_nodes: int = 20, n_windows: int = 8, seed: int = 0) -> np.ndarray:
    """
    Build a small demo connectivity series from a Watts-Strogatz sweep.

    Each window is the weighted adjacency of a Watts-Strogatz graph. The rewiring probability rises
    from window to window, so the series passes through the small-world transition.

    Parameters
    ----------
    n_nodes : int
        Nodes per window.
    n_windows : int
        Number of windows (rewiring-probability grid points).
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Connectivity tensor of shape ``(n_windows, n_nodes, n_nodes)``.

    Raises
    ------
    ValueError
        If ``n_windows < 1`` or ``n_nodes`` does not exceed the Watts-Strogatz degree.

    """
    if n_windows < 1:
        msg = f"n_windows must be at least 1, got {n_windows}."
        raise ValueError(msg)
    if n_nodes <= _WS_DEGREE:
        msg = f"n_nodes must exceed the Watts-Strogatz degree {_WS_DEGREE} (got {n_nodes})."
        raise ValueError(msg)
    probabilities = np.logspace(-2, 0, n_windows)
    mats = [
        nx.to_numpy_array(gen_weighted_sw(n_nodes, _WS_DEGREE, float(p), 1.0, seed_val=seed)) for p in probabilities
    ]
    return np.stack(mats, axis=0)


def run_pipeline(
    connectivity: np.ndarray,
    entropy_method: str = DEFAULT_ENTROPY_METHOD,
    curvature_method: str = "1d",
) -> dict[str, Any]:
    """
    Run the connectivity-to-curvature-entropy pipeline.

    Parameters
    ----------
    connectivity : np.ndarray
        Connectivity of shape ``(windows, nodes, nodes)`` (or ``(nodes, nodes)`` for one window).
    entropy_method : str
        Entropy estimator name (any key of ``hyphi.modeling.entropies.ESTIMATORS``).
    curvature_method : str
        Forman-Ricci method, ``"1d"`` (Forman) or ``"augmented"`` (augmented Forman).

    Returns
    -------
    dict
        ``{"graphs": curvature-annotated graphs, "entropy": (n_windows,) trace,
        "quantiles": (n_windows, 5) curvature quantiles}``.

    Raises
    ------
    ValueError
        If ``connectivity`` is not a square ``(nodes, nodes)`` matrix or ``(windows, nodes, nodes)``
        series; if ``curvature_method`` is unknown; or if ``entropy_method`` is unknown.

    """
    arr = np.asarray(connectivity, dtype=float)
    if arr.ndim not in (_MATRIX_NDIM, _SERIES_NDIM):
        msg = f"connectivity must be (nodes, nodes) or (windows, nodes, nodes), got shape {arr.shape}."
        raise ValueError(msg)
    if arr.shape[-1] != arr.shape[-2]:
        msg = f"connectivity matrices must be square, got last two dims {arr.shape[-2:]}."
        raise ValueError(msg)
    if curvature_method not in _VALID_CURVATURE_METHODS:
        valid = ", ".join(_VALID_CURVATURE_METHODS)
        msg = f"Unknown curvature method {curvature_method!r}; choose from: {valid}."
        raise ValueError(msg)
    get_estimator(entropy_method)  # raises for an unknown name

    # One window at a time, so that only one input graph is held beside the annotated copies.
    windows = arr[np.newaxis] if arr.ndim == _MATRIX_NDIM else arr
    curved = [compute_windowed_curvatures(build_sliding_window_graphs(w), method=curvature_method)[0] for w in windows]
    entropy = compute_entropy(curved, method=entropy_method)
    quantiles = vec_quantiles(curved, qs=list(_QUANTILES))
    return {"graphs": curved, "entropy": entropy, "quantiles": quantiles}


def _package_versions() -> dict[str, str]:
    """Installed versions of the libraries the values depend on."""
    versions = {}
    for name in _RECORDED_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def main(argv: list[str] | None = None) -> None:
    """Run the pipeline and write the entropy series, quantiles, a figure, and an environment record."""
    parser = argparse.ArgumentParser(description="Run the HyPhi curvature-entropy pipeline.")
    parser.add_argument("--input", type=str, default=None, help="path to a (windows, nodes, nodes) .npy file")
    parser.add_argument("--output", type=str, default="results", help="directory for the outputs")
    parser.add_argument("--method", type=str, default=DEFAULT_ENTROPY_METHOD, help="entropy estimator name")
    parser.add_argument("--nodes", type=int, default=20, help="nodes per window for the demo series")
    parser.add_argument("--windows", type=int, default=8, help="number of windows for the demo series")
    args = parser.parse_args(argv)

    connectivity = np.load(args.input) if args.input else demo_connectivity(args.nodes, args.windows)
    results = run_pipeline(connectivity, entropy_method=args.method)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    # The environment of the run, beside its results.
    environment = {
        "hyphi_version": version("hyphi"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": _package_versions(),
        "args": vars(args),
    }
    (out_dir / "environment.json").write_text(json.dumps(environment, indent=2))
    np.savetxt(out_dir / "entropy.csv", results["entropy"], delimiter=",")
    np.savetxt(out_dir / "quantiles.csv", results["quantiles"], delimiter=",")

    from hyphi.viz import plot_curvature_entropy  # noqa: PLC0415

    figure = plot_curvature_entropy(results["entropy"])
    figure.savefig(out_dir / "entropy.png", dpi=150, bbox_inches="tight")

    print(f"Pipeline complete over {len(results['entropy'])} windows. Wrote outputs to {out_dir}/")


if __name__ == "__main__":
    main()
