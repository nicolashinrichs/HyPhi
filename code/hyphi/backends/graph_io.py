"""
Convert NetworkX graphs to the arrays that the backends work on.

A graph with ``N`` nodes and ``E`` edges becomes

- ``n_nodes`` : int
- ``ei``, ``ej`` : int64 arrays of length ``E``, the endpoints of each edge
  (each undirected edge appears exactly once, ``ei < ej`` is not required)
- ``we`` : float64 array of length ``E``, the edge weights
- ``node_order`` : the node labels in index order, so curvature values can be
  mapped back onto the original NetworkX edges in ``G.edges()`` order

Node weights must be 1.0, the ``GraphRicciCurvature`` default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import networkx as nx

__all__ = ["GraphArrays", "graph_to_arrays"]


@dataclass(frozen=True)
class GraphArrays:
    """
    The arrays of one undirected weighted graph.

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    ei, ej : numpy.ndarray
        ``int64`` endpoint indices for each edge, length ``E``.
    we : numpy.ndarray
        ``float64`` edge weights, length ``E``.
    node_order : list
        Node labels in index order (``index -> original label``), so a
        per-edge curvature array lines up with ``G.edges()`` iteration order.

    """

    n_nodes: int
    ei: np.ndarray
    ej: np.ndarray
    we: np.ndarray
    node_order: list

    @property
    def n_edges(self) -> int:
        """Number of edges ``E``."""
        return int(self.we.shape[0])


def graph_to_arrays(graph: nx.Graph, weight: str = "weight") -> GraphArrays:
    """
    Convert a NetworkX graph to :class:`GraphArrays`.

    Parameters
    ----------
    graph : networkx.Graph
        Undirected weighted graph. Missing edge weights default to 1.0.
    weight : str
        Edge attribute holding the weight (default ``"weight"``).

    Returns
    -------
    GraphArrays
        Arrays in ``graph.edges()`` order.

    Raises
    ------
    ValueError
        If the graph is a ``MultiGraph`` (collapse parallel edges first), if a node has a
        ``weight`` other than 1, or if an edge weight is not strictly positive and finite.
        Take the absolute value of signed weights (CCORR) and drop edges of weight 0
        first.

    Notes
    -----
    The edges keep the order of ``graph.edges()`` without the self-loops. A self-loop is
    not a 1-simplex in the Forman sense, and in PLV/CCORR graphs it is the correlation of
    a channel with itself. ``compute_frc`` drops self-loops too (since 2.2.0).

    A directed graph is converted to an undirected one first, as in the reference library.

    """
    if graph.is_multigraph():
        raise ValueError(
            "graph_to_arrays: MultiGraph/MultiDiGraph is not supported; collapse parallel "
            "edges into a single weighted edge first."
        )
    if any(data.get(weight, 1.0) != 1.0 for _, data in graph.nodes(data=True)):
        raise ValueError(
            "graph_to_arrays: non-unit node weights are not supported. The kernels assume node "
            f"weight 1.0 (the GraphRicciCurvature default and the HyPhi convention); a node carries "
            f"a non-unit {weight!r} attribute, which would change the curvature versus compute_frc."
        )
    if graph.is_directed():
        graph = graph.to_undirected()

    node_order = list(graph.nodes())
    index = {label: i for i, label in enumerate(node_order)}

    ei_list: list[int] = []
    ej_list: list[int] = []
    we_list: list[float] = []
    for u, v, data in graph.edges(data=True):
        if u == v:
            continue
        ei_list.append(index[u])
        ej_list.append(index[v])
        we_list.append(float(data.get(weight, 1.0)))

    we_arr = np.asarray(we_list, dtype=np.float64)
    # `w <= 0` is False for NaN and inf. A window without variance gives a NaN correlation.
    if we_arr.size and (~((we_arr > 0.0) & np.isfinite(we_arr))).any():
        raise ValueError(
            "graph_to_arrays: all edge weights must be strictly positive and finite (the 1d Forman "
            "kernel uses 1/sqrt(weight)). Found a non-positive or non-finite (NaN/inf) weight; apply "
            "abs and remove zero-coupling / undefined edges first (signed CCORR values must be made "
            "positive)."
        )

    ei = np.asarray(ei_list, dtype=np.int64)
    ej = np.asarray(ej_list, dtype=np.int64)
    return GraphArrays(n_nodes=len(node_order), ei=ei, ej=ej, we=we_arr, node_order=node_order)
