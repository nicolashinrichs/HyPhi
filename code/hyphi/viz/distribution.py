"""
Distribution of the edge curvatures of one graph.

The entropy that HyPhi tracks over time summarises this distribution. The histogram here shows it
for one window, each bar in the colour its curvature has on the graph, and can outline the
distribution of a second window for comparison.
"""

# %% Import
from __future__ import annotations

from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .style import _theme, curvature_cmap, curvature_norm, rc_params

__all__ = [
    "plot_curvature_distribution",
]

_DEFAULT_BINS = 20


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def _finite(values: Any) -> np.ndarray:
    """Return the finite entries of an array-like as a flat float array."""
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def plot_curvature_distribution(
    values: np.ndarray,
    bins: int | np.ndarray | None = None,
    ax: Any = None,
    *,
    norm: Any = None,
    reference: np.ndarray | None = None,
    theme: str = "light",
) -> Any:
    """
    Plot the histogram of the edge curvatures of one graph.

    Parameters
    ----------
    values : array-like
        Curvature values, for example ``extract_curvatures(graph)``. Values that are not finite
        are left out.
    bins : int or array-like, optional
        Number of equal bins over the range of ``values`` and ``reference`` together, or the bin
        edges. 20 bins by default. Pass the same edges for every window of a series to keep the
        axis fixed.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.
    norm : matplotlib.colors.Normalize, optional
        Colour scale of the bars, each coloured at the centre of its bin. By default
        ``curvature_norm`` of ``values`` with ``quantile=0.9``, which is the default of
        ``plot_dyadic_graph``, so the bars have the colours of the edges.
    reference : array-like, optional
        Curvature values of a second graph, drawn as an outline in grey on the same bins.
    theme : {"light", "dark"}
        The page the figure is for.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing the histogram.

    """
    colors = _theme(theme)
    values = _finite(values)
    reference = None if reference is None else _finite(reference)
    pooled = values if reference is None else np.concatenate([values, reference])
    edges = np.histogram_bin_edges(pooled, bins=_DEFAULT_BINS if bins is None else bins)
    centres = (edges[:-1] + edges[1:]) / 2
    if norm is None:
        norm = curvature_norm(values, quantile=0.9)

    with mpl.rc_context(rc_params(theme) if ax is None else None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(4.0, 3.2), layout="constrained")
        else:
            fig = ax.figure
        ax.bar(
            centres,
            np.histogram(values, edges)[0],
            width=0.86 * np.diff(edges),
            color=curvature_cmap(theme)(norm(centres)),
            linewidth=0,
            zorder=2,
        )
        if reference is not None:
            ax.stairs(np.histogram(reference, edges)[0], edges, color=colors["muted"], linewidth=1.3, zorder=1)
        ax.set_xlim(edges[0] - np.diff(edges)[0] / 2, edges[-1] + np.diff(edges)[-1] / 2)
        ax.set_xlabel("edge curvature")
        ax.set_ylabel("edges")
    return fig


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
