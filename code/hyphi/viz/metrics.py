"""
Time-series plots and animation of the geometric metrics.

The curvature-distribution entropy (and other per-window scalars) describe how a dyadic graph
reshapes itself across an interaction. These helpers render that series as a static plot and as
an animation that reveals it window by window. Both return standard Matplotlib objects.
"""

# %% Import
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from .style import _theme, rc_params

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "animate_curvature_entropy",
    "plot_curvature_entropy",
]

# The series: a line with a dot on every window.
_SERIES: dict[str, Any] = {"linewidth": 1.6, "marker": "o", "markersize": 3.2}
# A marked window: an open circle, large enough to hide the dots of the windows next to it.
_MARK: dict[str, Any] = {"linestyle": "none", "marker": "o", "markersize": 10, "markeredgewidth": 2.0}


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def _series(entropy: np.ndarray, x: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Return the series and its horizontal axis as arrays of one length, or raise."""
    entropy = np.asarray(entropy, dtype=float)
    x = np.asarray(x) if x is not None else np.arange(len(entropy))
    if len(x) != len(entropy):
        msg = f"x has length {len(x)} but entropy has {len(entropy)}; they must match one-to-one."
        raise ValueError(msg)
    return entropy, x


def plot_curvature_entropy(
    entropy: np.ndarray,
    x: np.ndarray | None = None,
    ax: Any = None,
    ylabel: str = "curvature entropy (nats)",
    *,
    xlabel: str = "window",
    onset: float | None = None,
    mark: int | Sequence[int] | None = None,
    theme: str = "light",
) -> Any:
    """
    Plot a curvature-entropy (or any per-window scalar) series.

    Parameters
    ----------
    entropy : array-like
        One value per window.
    x : array-like, optional
        The horizontal axis (window index by default), for example the centre of each window in
        seconds.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.
    ylabel : str
        Label for the value axis.
    xlabel : str
        Label for the horizontal axis.
    onset : float, optional
        A known change, in the units of ``x``, drawn as a dashed vertical line.
    mark : int or sequence of int, optional
        Index of one window, or of several, to mark with an open circle, for example the window
        whose graph is shown beside the series.
    theme : {"light", "dark"}
        The page a new figure is for. On an axes that is passed in, the series takes the colour of
        the axis labels of that axes and the marked windows are filled with its background, so the
        series shows on any axes.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing the series.

    """
    colors = _theme(theme)
    entropy, x = _series(entropy, x)
    with mpl.rc_context(rc_params(theme) if ax is None else None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            ink, page = colors["ink"], colors["page"]
        else:
            fig = ax.figure
            ink, page = ax.xaxis.label.get_color(), ax.get_facecolor()
        if onset is not None:
            ax.axvline(onset, color=ink, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.plot(x, entropy, color=ink, zorder=2, **_SERIES)
        if mark is not None:
            marked = np.atleast_1d(mark)
            ax.plot(x[marked], entropy[marked], markerfacecolor=page, markeredgecolor=ink, zorder=3, **_MARK)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    return fig


def animate_curvature_entropy(
    entropy: np.ndarray,
    x: np.ndarray | None = None,
    interval: int = 100,
    *,
    xlabel: str = "window",
    theme: str = "light",
) -> FuncAnimation:
    """
    Animate a curvature-entropy series being traced window by window.

    Parameters
    ----------
    entropy : array-like
        One value per window.
    x : array-like, optional
        The horizontal axis (window index by default).
    interval : int
        Delay between frames in milliseconds.
    xlabel : str
        Label for the horizontal axis.
    theme : {"light", "dark"}
        The page the animation is for.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        The animation; save it with ``.save(...)`` or embed it in a notebook.

    """
    colors = _theme(theme)
    entropy, x = _series(entropy, x)
    with mpl.rc_context(rc_params(theme)):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        # Set limits from the finite data only, so an empty or all-non-finite series leaves matplotlib
        # defaults instead of crashing on a zero-size or NaN reduction.
        finite = entropy[np.isfinite(entropy)]
        if len(x):
            ax.set_xlim(float(np.min(x)), float(np.max(x)) if len(x) > 1 else float(np.min(x)) + 1.0)
        if finite.size:
            spread = float(finite.max() - finite.min()) or 1.0
            ax.set_ylim(float(finite.min()) - 0.05 * spread, float(finite.max()) + 0.05 * spread)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("curvature entropy (nats)")
        (line,) = ax.plot([], [], color=colors["ink"], **_SERIES)

        def _update(frame: int) -> tuple[Any, ...]:
            line.set_data(x[: frame + 1], entropy[: frame + 1])
            return (line,)

        return FuncAnimation(fig, _update, frames=len(entropy), interval=interval, blit=True)


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
