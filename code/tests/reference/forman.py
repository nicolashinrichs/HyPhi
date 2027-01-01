"""
Forman-Ricci curvature of the edges of a weighted graph, from the published formula.

Sources
-------
- Forman, R. (2003). Bochner's method for cell complexes and combinatorial Ricci curvature.
  Discrete & Computational Geometry 29, 323-374.
- Sreejith, R. P., Mohanraj, K., Jost, J., Saucan, E. and Samal, A. (2016). Forman curvature for
  complex networks. Journal of Statistical Mechanics 2016, 063206.
- Samal, A. et al. (2018). Comparative analysis of two discretizations of Ricci curvature for
  complex networks. Scientific Reports 8, 8650 (equations 7 to 10).
"""

import math

import numpy as np

FACE_WEIGHTS = ("unit", "area")


def neighbour_sets(weights: np.ndarray) -> list[set[int]]:
    """Return the set of neighbours of every node (entries greater than zero, diagonal excluded)."""
    w = np.asarray(weights, dtype=float)
    return [{int(j) for j in np.flatnonzero(w[i] > 0) if j != i} for i in range(w.shape[0])]


def triangle_weight(face_weight: str, w_e: float, w_a: float, w_b: float) -> float:
    """
    Weight of the triangle whose three edges weigh ``w_e``, ``w_a`` and ``w_b``.

    ``"unit"`` is the choice of Samal et al. (2018), who give every triangle the weight 1.
    ``"area"`` is the choice documented by HyPhi, ``(w_e w_a w_b)^(2/3)``, the square of the
    geometric mean of the three edge weights. Forman's formula holds for any positive cell weights.
    """
    if face_weight == "unit":
        return 1.0
    if face_weight == "area":
        return (w_e * w_a * w_b) ** (2.0 / 3.0)
    raise ValueError(f"face_weight must be one of {FACE_WEIGHTS}, got {face_weight!r}")


def forman_ricci(
    weights: np.ndarray, face_weight: str | None = None, node_weights: np.ndarray | None = None
) -> np.ndarray:
    """
    Forman-Ricci curvature of every edge of a weighted graph.

    For an edge ``e`` with weight ``w_e`` (Samal et al. 2018, equation 9; Forman 2003)::

        F(e) = w_e * [ sum_{f > e} w_e / w_f  +  sum_{v < e} w_v / w_e
                       - sum_{e' || e} | sum_{f > e, e'} sqrt(w_e w_e') / w_f
                                         - sum_{v < e, e'} w_v / sqrt(w_e w_e') | ]

    ``f > e`` runs over the two-dimensional cells that contain ``e``, ``v < e`` over its two end
    nodes, and ``e' || e`` over the edges parallel to ``e``: those that share with ``e`` a node or
    a two-dimensional cell, but not both. All weights are positive.

    Without faces (``face_weight=None``) the first sum is empty and every other edge at either end
    is parallel, which gives equation 7 of Samal et al. (2018) and the formula of Sreejith et al.
    (2016)::

        F(e) = w_e * [ w_u / w_e + w_v / w_e - sum_{e_u} w_u / sqrt(w_e w_e_u)
                                             - sum_{e_v} w_v / sqrt(w_e w_e_v) ]

    With faces, every triangle of the graph is a two-dimensional cell. Two edges of one triangle
    share a node, so an edge parallel to ``e`` shares a node with ``e`` and lies in no triangle
    with it, and the first inner sum is empty for every parallel edge.

    Parameters
    ----------
    weights : np.ndarray
        Symmetric ``(n, n)`` array of edge weights; zero means no edge.
    face_weight : {None, "unit", "area"}
        ``None`` for the graph without faces, otherwise the weight of a triangle (see
        :func:`triangle_weight`).
    node_weights : np.ndarray, optional
        Node weights ``w_v``; 1 for every node if omitted.

    Returns
    -------
    np.ndarray
        Symmetric ``(n, n)`` array holding the curvature of each edge, NaN where there is no edge.

    """
    w = np.asarray(weights, dtype=float)
    n = w.shape[0]
    w_node = np.ones(n) if node_weights is None else np.asarray(node_weights, dtype=float)
    nbrs = neighbour_sets(w)
    curvature = np.full((n, n), np.nan)
    for u in range(n):
        for v in nbrs[u]:
            if v < u:
                continue
            w_e = float(w[u, v])
            apexes: set[int] = set()
            faces = 0.0
            if face_weight is not None:
                apexes = nbrs[u] & nbrs[v]
                faces = sum(w_e / triangle_weight(face_weight, w_e, float(w[u, x]), float(w[v, x])) for x in apexes)
            nodes = (w_node[u] + w_node[v]) / w_e
            parallel = 0.0
            for end, other in ((u, v), (v, u)):
                for x in nbrs[end] - {other}:
                    if x in apexes:
                        continue  # the edge (end, x) shares a node and a triangle with e: not parallel
                    parallel += abs(0.0 - w_node[end] / math.sqrt(w_e * float(w[end, x])))
            curvature[u, v] = curvature[v, u] = w_e * (faces + nodes - parallel)
    return curvature


def forman_unweighted(adjacency: np.ndarray) -> np.ndarray:
    """
    Forman-Ricci curvature of an unweighted graph without faces: ``F(e) = 4 - deg(u) - deg(v)``.

    Equation 8 of Samal et al. (2018), the unit-weight case of Sreejith et al. (2016).

    Returns
    -------
    np.ndarray
        Symmetric ``(n, n)`` array, NaN where there is no edge.

    """
    nbrs = neighbour_sets(adjacency)
    n = len(nbrs)
    curvature = np.full((n, n), np.nan)
    for u in range(n):
        for v in nbrs[u]:
            curvature[u, v] = 4 - len(nbrs[u]) - len(nbrs[v])
    return curvature


def forman_augmented_unweighted(adjacency: np.ndarray) -> np.ndarray:
    """
    Augmented Forman-Ricci curvature of an unweighted graph: ``F#(e) = 4 - deg(u) - deg(v) + 3 m``.

    ``m`` is the number of triangles that contain the edge (Samal et al. 2018, equation 10).

    Returns
    -------
    np.ndarray
        Symmetric ``(n, n)`` array, NaN where there is no edge.

    """
    nbrs = neighbour_sets(adjacency)
    curvature = forman_unweighted(adjacency)
    for u in range(len(nbrs)):
        for v in nbrs[u]:
            curvature[u, v] += 3 * len(nbrs[u] & nbrs[v])
    return curvature
