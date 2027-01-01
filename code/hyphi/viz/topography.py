"""
Node-value topography for sensor or region layouts.

Renders a per-node scalar (for example a node's mean edge curvature or a centrality) as a
coloured scatter at 2D sensor or region positions. With electrode positions this is a scalp
topography; with ROI centroids it is a cortical map. True interpolated scalp maps with head
geometry are MNE's job (``mne.viz.plot_topomap``); this gives the position-aware scatter that
shares HyPhi's curvature colormap and does not depend on a montage.
"""

# %% Import
from __future__ import annotations

from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from .style import _draw_key, _theme, curvature_cmap, curvature_norm, rc_params

__all__ = [
    "plot_node_topography",
]

_XY_NDIM = 2  # positions are 2D
_N_COORDS = 2  # each position has an x and a y


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def plot_node_topography(
    values: np.ndarray,
    positions: np.ndarray,
    ax: Any = None,
    node_size: int = 200,
    diverging: bool = True,
    title: str | None = None,
    *,
    theme: str = "light",
) -> Any:
    """
    Plot per-node values at 2D positions.

    Parameters
    ----------
    values : array-like
        One scalar per node.
    positions : array-like
        Node positions of shape ``(n_nodes, 2)``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.
    node_size : int
        Marker size.
    diverging : bool
        If True, use the shared diverging curvature colormap centred on 0, with limits at the 0.9
        quantile of the magnitudes as in ``plot_dyadic_graph``; otherwise a sequential colormap
        from the smallest to the largest value.
    title : str, optional
        Plot title; none by default.
    theme : {"light", "dark"}
        The page the figure is for.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing the topography, with a small colour key below the nodes.

    """
    colors = _theme(theme)
    values = np.asarray(values, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != _XY_NDIM or positions.shape[1] != _N_COORDS or positions.shape[0] != values.shape[0]:
        msg = f"positions must be (n_nodes, 2) matching values; got {positions.shape} and {values.shape}"
        raise ValueError(msg)

    if diverging:
        cmap, norm = curvature_cmap(theme), curvature_norm(values, quantile=0.9)
    else:
        finite = values[np.isfinite(values)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        cmap, norm = plt.get_cmap("viridis"), Normalize(low, high if high > low else low + 1.0)

    with mpl.rc_context(rc_params(theme) if ax is None else None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
        else:
            fig = ax.figure
        ax.scatter(
            positions[:, 0],
            positions[:, 1],
            c=values,
            cmap=cmap,
            norm=norm,
            s=node_size,
            edgecolors=colors["ink"],  # in both themes, so that a node in a colour close to the page still shows
            linewidths=1.3,
        )
        if len(values):
            _draw_key(ax, cmap, norm, theme)
            # Room for the nodes at every side, and for the colour key below.
            spans = np.ptp(positions, axis=0)
            margin = 0.08 * (float(spans.max()) or 1.0)
            ax.set_xlim(positions[:, 0].min() - margin, positions[:, 0].max() + margin)
            ax.set_ylim(positions[:, 1].min() - 2 * margin, positions[:, 1].max() + margin)
        if title:
            ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_axis_off()
    return fig


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
