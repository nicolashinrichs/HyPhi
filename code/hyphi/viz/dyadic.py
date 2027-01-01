"""
Dyadic graph layout for hyperscanning networks.

Renders an inter-brain network with the two brains side by side: brain A on a ring at the left,
brain B on a ring at the right, intra-brain edges as chords of each ring and inter-brain edges
spanning the gap. Edges are coloured by curvature when the graph carries it, using the shared
diverging curvature colormap, with a small colour key in place of a colorbar.
"""

# %% Import
from __future__ import annotations

import warnings
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

from .style import PERSON_COLORS, _draw_key, _theme, curvature_cmap, curvature_norm, rc_params

__all__ = [
    "plot_dyadic_graph",
]

# Edge attributes the curvature functions write: FRC/AFRC -> formanCurvature, ORC -> ricciCurvature.
_KNOWN_CURVATURE_ATTRS = ("formanCurvature", "ricciCurvature")

_RING_DISTANCE = 2.6  # between the centres of the two rings, which have radius 1
_LAYOUT_WIDTH = _RING_DISTANCE + 2.0  # of the two rings together
_BEND = 0.18  # how far the middle of an edge is pushed sideways, as a fraction of its length
_CURVE_POINTS = 24  # points of the polyline that draws one edge
_MAX_NODE_SIZE = 330.0  # points squared, reached up to 8 nodes per brain
_MAX_OUTLINE_WIDTH, _OUTLINE_SHARE = 1.3, 0.11  # of a node: points, and the share of its diameter for small nodes
_MAX_EDGE_WIDTH, _MIN_EDGE_WIDTH = 2.6, 0.6  # points; the widest up to 64 edges
_FULL_WIDTH_EDGES = 64


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def _ring_layout(n_a: int, n_b: int) -> np.ndarray:
    """
    Place the nodes of the two brains on two rings of radius 1 side by side.

    Node 0 of each brain sits where the rings face each other and the others follow round the ring;
    brain B is the mirror image of brain A.
    """
    xy = np.empty((n_a + n_b, 2))
    for start, count, side in ((0, n_a, -1.0), (n_a, n_b, 1.0)):
        angle = 2 * np.pi * np.arange(count) / max(count, 1)
        xy[start : start + count] = np.column_stack([side * (_RING_DISTANCE / 2 - np.cos(angle)), np.sin(angle)])
    return xy


def _curve(p: np.ndarray, q: np.ndarray, away_from: np.ndarray) -> np.ndarray:
    """Return a quadratic curve from p to q whose middle is pushed sideways, away from a point."""
    middle = (p + q) / 2
    normal = np.array([p[1] - q[1], q[0] - p[0]])
    if normal @ (middle - away_from) < 0:
        normal = -normal
    s = np.linspace(0.0, 1.0, _CURVE_POINTS)[:, None]
    return (1 - s) ** 2 * p + 2 * s * (1 - s) * (middle + _BEND * normal) + s**2 * q


def plot_dyadic_graph(
    graph: nx.Graph,
    split: int | None = None,
    curvature: str | None = None,
    node_size: float | None = None,
    ax: Any = None,
    *,
    norm: Any = None,
    edge_width: float | None = None,
    key: bool | tuple[float, float, float, float] = True,
    theme: str = "light",
) -> Any:
    """
    Draw a dyadic inter-brain graph with the two brains side by side.

    Each brain is a ring of nodes, and the layout depends only on the number of nodes, so the
    graphs of successive windows can be compared edge by edge. Edges are curved; edges between the
    two brains are drawn on top of those within a brain and, among the coloured ones, the most
    negative last.

    Parameters
    ----------
    graph : nx.Graph
        Inter-brain graph. Nodes are ordered so the first ``split`` belong to brain A and the
        rest to brain B.
    split : int, optional
        Number of brain-A nodes; defaults to half the nodes.
    curvature : str, optional
        Edge attribute used to colour edges. When omitted, the first known curvature attribute
        present on the edges is used (``formanCurvature`` for FRC and AFRC, ``ricciCurvature``
        for ORC).
    node_size : float, optional
        Node marker size in points squared. By default 330 for up to 8 nodes per brain and smaller
        in proportion for more. The outline of a small node is thinner, so that its colour shows.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.
    norm : matplotlib.colors.Normalize, optional
        Colour scale of the curvature, for example one ``curvature_norm`` of the values of several
        graphs, shared by their figures. By default ``curvature_norm`` of the drawn values with
        ``quantile=0.9``: symmetric about 0, and the tenth of the edges with the largest magnitudes
        gets the end colours.
    edge_width : float, optional
        Line width of the edges in points. By default 2.6 for up to 64 edges and thinner for more.
    key : bool or tuple of float
        Whether to draw the colour key when edges are coloured. A tuple ``(x, y, width, height)``
        in fractions of the axes places it elsewhere than at the bottom centre.
    theme : {"light", "dark"}
        The page the figure is for.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing the dyadic layout. Edges that carry the curvature attribute are
        coloured by it; the others are grey, or have the text colour when no edge carries it.

    """
    colors = _theme(theme)
    nodes = sorted(graph.nodes())
    n = len(nodes)
    if split is None:
        split = n // 2
    index = {node: i for i, node in enumerate(nodes)}

    xy = _ring_layout(split, n - split)

    # Resolve the curvature attribute: auto-detect a known one when unspecified, and warn if an
    # explicit attribute is absent while the graph actually carries a different known curvature
    # (otherwise an ORC graph asked for "formanCurvature" would be drawn uncoloured with no signal).
    if curvature is None:
        curvature = next((attr for attr in _KNOWN_CURVATURE_ATTRS if nx.get_edge_attributes(graph, attr)), None)
    elif not nx.get_edge_attributes(graph, curvature):
        present = [attr for attr in _KNOWN_CURVATURE_ATTRS if nx.get_edge_attributes(graph, attr)]
        if present:
            warnings.warn(
                f"plot_dyadic_graph: no edge carries {curvature!r}, but the graph has {present}; edges will be "
                "drawn uncoloured. Pass curvature= one of those to colour them.",
                stacklevel=2,
            )

    # One curve per edge. An edge within a brain bends away from the centre of that brain, an edge
    # between the brains away from the point between the two centres.
    centres = [xy[part].mean(axis=0) if xy[part].size else np.zeros(2) for part in (slice(0, split), slice(split, n))]
    between_centres = (centres[0] + centres[1]) / 2
    coloured, other = [], []
    for u, v, data in graph.edges(data=True):
        i, j = index[u], index[v]
        between = (i < split) != (j < split)
        segment = _curve(xy[i], xy[j], between_centres if between else centres[0 if i < split else 1])
        if curvature is not None and curvature in data:
            coloured.append((between, -float(data[curvature]), segment))
        else:
            other.append((between, 0.0, segment))
    # Edges without curvature get one plain colour. Within-brain edges come first and between-brain
    # edges on top; among the coloured ones the most negative is drawn last.
    coloured.sort(key=lambda edge: edge[:2])
    other.sort(key=lambda edge: edge[0])
    n_edges = len(coloured) + len(other)
    if edge_width is None:
        edge_width = float(
            np.clip(_MAX_EDGE_WIDTH * np.sqrt(_FULL_WIDTH_EDGES / max(n_edges, 1)), _MIN_EDGE_WIDTH, _MAX_EDGE_WIDTH)
        )
    if node_size is None:
        node_size = min(_MAX_NODE_SIZE, 8 * _MAX_NODE_SIZE / max(split, n - split, 1))

    with mpl.rc_context(rc_params(theme) if ax is None else None):
        if ax is None:
            fig = plt.figure(figsize=(6.0, 3.5))
            ax = fig.add_axes((0.0, 0.06, 1.0, 0.94))  # the strip below holds the numbers of the colour key
        else:
            fig = ax.figure
        if other:
            plain = colors["muted"] if coloured else colors["ink"]
            lines = LineCollection([edge[2] for edge in other], colors=plain, zorder=1)
            lines.set(linewidths=edge_width, capstyle="round")
            ax.add_collection(lines)
        if coloured:
            values = np.array([-edge[1] for edge in coloured])
            if norm is None:
                norm = curvature_norm(values, quantile=0.9)
            norm.autoscale_None(values)
            cmap = curvature_cmap(theme)
            lines = LineCollection([edge[2] for edge in coloured], cmap=cmap, norm=norm, zorder=1.5)
            lines.set(array=values, linewidths=edge_width, capstyle="round")
            ax.add_collection(lines)
            if key:
                _draw_key(ax, cmap, norm, theme, None if key is True else key, "curvature")
        outline_width = min(_MAX_OUTLINE_WIDTH, _OUTLINE_SHARE * float(np.sqrt(node_size)))
        for part, fill in zip((slice(0, split), slice(split, n)), PERSON_COLORS, strict=True):
            if xy[part].size:
                ax.scatter(
                    *xy[part].T,
                    s=node_size,
                    color=fill,
                    edgecolors=colors["outline"],
                    linewidths=outline_width,
                    zorder=2,
                )
        # Room for the nodes at every side, and for the colour key below.
        ax.set_xlim(-_LAYOUT_WIDTH / 2 - 0.28, _LAYOUT_WIDTH / 2 + 0.28)
        ax.set_ylim(-1.42, 1.28)
        ax.set_aspect("equal")
        ax.set_axis_off()
    return fig


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
