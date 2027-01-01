"""
Shared visual style for HyPhi figures.

Curvature is signed, so it is shown on a diverging scale with limits that are symmetric about 0 and
come from the data. A fixed range from -1 to 1 would clip Forman-Ricci curvature, whose values can
exceed 1 in magnitude. Negative curvature is red and positive curvature blue, as in the figures of
GraphRicciCurvature, and 0 has the colour of the text.

The theme ``"light"`` is for a white page and ``"dark"`` for a dark one. They differ in the colours of
the page, the text and the lines and in the lightness of the curvature scale.
"""

# %% Import
from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib import font_manager, rcParams
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, TwoSlopeNorm

__all__ = [
    "CURVATURE_CMAP",
    "PERSON_COLORS",
    "THEMES",
    "curvature_cmap",
    "curvature_norm",
    "rc_params",
]

#: Colours of each theme: the page, the text and lines (ink), a grey for what is secondary (muted),
#: a tint of the page for bands (faint), the outline of the nodes, and the seven stops of the
#: curvature scale from its negative end over 0 to its positive end.
THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "page": "#FFFFFF",
        "ink": "#1F1F1F",
        "muted": "#8C8C8C",
        "faint": "#E9E9E9",
        "outline": "#1F1F1F",
        "curvature": ("#D8503F", "#B93A2E", "#5A231C", "#1F1F1F", "#1E3559", "#2D63B5", "#4580DC"),
    },
    "dark": {
        "page": "#0D1117",
        "ink": "#E6EDF3",
        "muted": "#8B949E",
        "faint": "#222933",
        "outline": "#0D1117",
        "curvature": ("#E5534B", "#EC7466", "#F2C9C1", "#E6EDF3", "#C9DAF7", "#8AB4F5", "#5B8EF0"),
    },
}

#: Fill colours of the nodes of person A and person B, in both themes.
PERSON_COLORS = ("#DDAA33", "#4DB3A0")

# Where the seven stops sit on the scale: the limit, 0.45 and 0.12 of it on either side, and 0.
_CURVATURE_STOPS = (0.0, 0.275, 0.44, 0.5, 0.56, 0.725, 1.0)
_CURVATURE_LEVELS = 257  # an odd number, so that the middle level is exactly the colour of 0
# The first of these that is installed sets the text; the last one ships with Matplotlib.
_FONT_FAMILIES = ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans")
_KEY_BOUNDS = (0.39, 0.035, 0.22, 0.028)  # the colour key, in fractions of the axes it sits in
_KEY_SAMPLES = 256  # colour samples along the key of a continuous scale


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def _theme(theme: str) -> dict[str, Any]:
    """Return the colours of a theme, or raise for a name that is not one."""
    if theme not in THEMES:
        msg = f"theme must be one of {sorted(THEMES)}, got {theme!r}"
        raise ValueError(msg)
    return THEMES[theme]


def curvature_cmap(theme: str = "light") -> LinearSegmentedColormap:
    """
    Return the diverging curvature colormap of a theme.

    Parameters
    ----------
    theme : {"light", "dark"}
        The page the figure is for.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        Red at its lower end (negative curvature), blue at its upper end (positive curvature) and
        the text colour of the theme in the middle (0). It has 257 levels; pass its ``N`` as the
        number of colours of a ``BoundaryNorm``.

    """
    stops = list(zip(_CURVATURE_STOPS, _theme(theme)["curvature"], strict=True))
    return LinearSegmentedColormap.from_list(f"hyphi_curvature_{theme}", stops, N=_CURVATURE_LEVELS)


#: The curvature colormap of the light theme: negative red, positive blue, 0 dark.
CURVATURE_CMAP = curvature_cmap("light")


def curvature_norm(values: np.ndarray, quantile: float | None = None) -> TwoSlopeNorm:
    """
    Build a diverging normalisation centred on 0 with symmetric limits from the data.

    Parameters
    ----------
    values : array-like
        Curvature values to be coloured. Pass the values of several graphs together for one scale
        across their figures.
    quantile : float, optional
        Take the limit as this quantile of ``|values|``, between 0 and 1, instead of their maximum.
        Values beyond the limit get the end colours, so a few extreme values do not flatten the
        colours of all the others.

    Returns
    -------
    matplotlib.colors.TwoSlopeNorm
        Centred at 0 with ``vmin = -m`` and ``vmax = m``. Without ``quantile``,
        ``m = max(|finite values|)``, so no value is clipped. Falls back to a unit range for empty
        or all-zero input.

    """
    if quantile is not None and not 0 < quantile <= 1:
        msg = f"quantile must be above 0 and at most 1, got {quantile!r}"
        raise ValueError(msg)
    arr = np.asarray(list(values), dtype=float)
    magnitudes = np.abs(arr[np.isfinite(arr)])
    magnitude = 0.0
    if magnitudes.size and quantile is not None:
        magnitude = float(np.quantile(magnitudes, quantile))
    if magnitudes.size and magnitude == 0.0:  # no quantile, or a quantile that falls on the zeros
        magnitude = float(magnitudes.max())
    if magnitude == 0.0:
        magnitude = 1.0
    return TwoSlopeNorm(vcenter=0.0, vmin=-magnitude, vmax=magnitude)


def rc_params(theme: str = "light", font_size: float = 11.0) -> dict[str, Any]:
    """
    Return the Matplotlib settings of a theme, for ``matplotlib.rc_context``.

    The plotting functions of :mod:`hyphi.viz` use them for every figure they create. An axes that
    is passed to one of them keeps the settings it was created with, so create it inside
    ``matplotlib.rc_context(rc_params(theme))`` to give it the same look.

    Parameters
    ----------
    theme : {"light", "dark"}
        The page the figure is for.
    font_size : float
        Size of the axis labels in points; tick labels are one point smaller.

    Returns
    -------
    dict
        Settings for the text, the axes, the ticks and the page colour. The font family is one
        name, the first of Arial, Helvetica, Liberation Sans and Nimbus Sans that is installed, or
        else DejaVu Sans.

    """
    colors = _theme(theme)
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in _FONT_FAMILIES if name in installed), _FONT_FAMILIES[-1])
    return {
        # One named family: Matplotlib looks a generic family up when the figure is drawn, after the
        # context has ended, and warns about every name of a list that it cannot find.
        "font.family": [family],
        "font.size": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "axes.linewidth": 0.8,
        "axes.edgecolor": colors["ink"],
        "axes.labelcolor": colors["ink"],
        "text.color": colors["ink"],
        "xtick.color": colors["ink"],
        "ytick.color": colors["ink"],
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": colors["page"],
        "figure.facecolor": colors["page"],
    }


def _number(value: float) -> str:
    """Format a tick value with two significant digits and a true minus sign."""
    text = np.format_float_positional(float(f"{value:.2g}"), trim="-")
    return text.replace("-", "\N{MINUS SIGN}")


def _draw_key(
    ax: Any,
    cmap: Any,
    norm: Any,
    theme: str,
    bounds: tuple[float, float, float, float] | None = None,
    label: str = "",
) -> Any:
    """
    Draw a small colour key inside an axes and return its axes.

    A ``BoundaryNorm`` gives one flat swatch per class, with ticks on the first, the middle and the
    last class; any other norm gives the scale from ``vmin`` to ``vmax``, with a tick at 0 when 0
    lies between them. ``bounds`` is ``(x, y, width, height)`` in fractions of the axes, by default
    the bottom centre. The text is 1.5 points smaller than the current font size.
    """
    ink = _theme(theme)["ink"]
    size = rcParams["font.size"] - 1.5
    key = ax.inset_axes(_KEY_BOUNDS if bounds is None else bounds)
    if isinstance(norm, BoundaryNorm):
        edges = np.asarray(norm.boundaries, dtype=float)
        centres = (edges[:-1] + edges[1:]) / 2
        ticks = [centres[0], centres[len(centres) // 2], centres[-1]]
    else:
        edges = np.linspace(norm.vmin, norm.vmax, _KEY_SAMPLES + 1)
        centres = (edges[:-1] + edges[1:]) / 2
        ticks = [norm.vmin, 0.0, norm.vmax] if norm.vmin < 0 < norm.vmax else [norm.vmin, norm.vmax]
    key.pcolormesh(edges, [0.0, 1.0], centres[None], cmap=cmap, norm=norm)
    key.set_yticks([])
    key.set_xticks(ticks, [_number(tick) for tick in ticks])
    key.tick_params(length=2.5, labelsize=size, pad=1.5, color=ink, labelcolor=ink)
    for spine in key.spines.values():
        spine.set_visible(False)
    if label:
        key.xaxis.set_label_position("top")
        key.set_xlabel(label, fontsize=size + 0.5, labelpad=3, color=ink)
    return key


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
