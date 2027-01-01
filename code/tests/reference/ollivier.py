"""
Ollivier-Ricci curvature of the edges of a weighted graph, with the transport cost from a linear programme.

Sources
-------
- Ollivier, Y. (2009). Ricci curvature of Markov chains on metric spaces. Journal of Functional
  Analysis 256, 810-864 (definition 3: ``kappa(x, y) = 1 - W1(m_x, m_y) / d(x, y)``).
- Lin, Y., Lu, L. and Yau, S.-T. (2011). Ricci curvature of graphs. Tohoku Mathematical Journal 63,
  605-627 (the lazy walk that keeps a share ``alpha`` of the mass at the node).
- Ni, C.-C., Lin, Y.-Y., Luo, F. and Gao, J. (2019). Community detection on networks with Ricci
  flow. Scientific Reports 9, 9984 (the masses ``m_x^{alpha, p}`` and ``d`` as the shortest-path
  length).
- Villani, C. (2009). Optimal Transport: Old and New. Springer (the Kantorovich linear programme).
- Floyd, R. W. (1962). Algorithm 97: shortest path. Communications of the ACM 5, 345.
"""

import math
import warnings
from typing import Any

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

METRICS = ("inverse", "neglog", "raw")
DENOMINATORS = ("geodesic", "edge")
LP_TOLERANCE = 1e-10  # smallest feasibility tolerance HiGHS accepts


def edge_lengths(weights: np.ndarray, metric: str = "inverse") -> np.ndarray:
    """
    Turn a matrix of coupling weights into a matrix of edge lengths.

    The curvature is defined on a metric graph. HyPhi documents three maps from a coupling weight
    ``w`` to a length: ``"inverse"`` gives ``1 / w``, ``"neglog"`` gives ``-log(w)`` (a length only
    for ``0 < w < 1``) and ``"raw"`` gives ``w`` itself.

    Returns
    -------
    np.ndarray
        Symmetric ``(n, n)`` array of lengths: infinity where there is no edge, zero on the diagonal.

    """
    w = np.asarray(weights, dtype=float)
    lengths = np.full(w.shape, np.inf)
    edge = w > 0
    np.fill_diagonal(edge, False)
    if metric == "inverse":
        lengths[edge] = 1.0 / w[edge]
    elif metric == "neglog":
        lengths[edge] = -np.log(w[edge])
    elif metric == "raw":
        lengths[edge] = w[edge]
    else:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    if not (lengths[edge] > 0).all():
        raise ValueError(f"metric {metric!r} gives a length that is not positive")
    np.fill_diagonal(lengths, 0.0)
    return lengths


def shortest_path_lengths(lengths: np.ndarray) -> np.ndarray:
    """
    All-pairs shortest-path lengths by the Floyd-Warshall recursion.

    ``d_k(i, j) = min(d_{k-1}(i, j), d_{k-1}(i, k) + d_{k-1}(k, j))`` (Floyd 1962). Pairs in
    different components keep the distance infinity.
    """
    dist = np.array(lengths, dtype=float)
    for k in range(dist.shape[0]):
        dist = np.minimum(dist, dist[:, k, None] + dist[None, k, :])
    return dist


def neighbour_measure(
    lengths: np.ndarray, node: int, alpha: float = 0.5, base: float = math.e, exp_power: float = 0.0
) -> np.ndarray:
    """
    Probability measure that the walk started at ``node`` puts on the graph.

    The node keeps the mass ``alpha`` and each neighbour ``y`` gets
    ``(1 - alpha) * base^(-l(x, y)^p) / C``, where ``l(x, y)`` is the length of the edge, ``p`` is
    ``exp_power`` and ``C`` normalises the neighbour masses to ``1 - alpha`` (Ni et al. 2019, with
    base e; GraphRicciCurvature takes the base as an argument). With ``p = 0`` or ``base = 1`` the
    neighbours share the mass equally, the lazy walk of Lin, Lu and Yau (2011). A node without
    neighbours keeps all the mass.

    Ni et al. (2019) write the exponent as ``d(x, y)^p`` and describe it as the weight of the edge
    (their appendix D.2: "exponential in the edge weight"), which is the reading taken here. It
    differs from the shortest-path length only for an edge that is longer than a detour.

    The masses are a probability measure for ``0 <= alpha <= 1`` only. They are computed from their
    logarithms, so they do not underflow for long edges.

    Returns
    -------
    np.ndarray
        Vector of length ``n`` that sums to 1.

    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha!r}")
    length = np.asarray(lengths, dtype=float)
    nbrs = np.array([j for j in range(length.shape[0]) if j != node and np.isfinite(length[node, j])], dtype=int)
    measure = np.zeros(length.shape[0])
    if nbrs.size == 0:
        measure[node] = 1.0
        return measure
    log_mass = -(length[node, nbrs] ** exp_power) * math.log(base)
    mass = np.exp(log_mass - log_mass.max())
    measure[nbrs] = (1.0 - alpha) * mass / mass.sum()
    measure[node] += alpha
    return measure


def wasserstein_1(mu: np.ndarray, nu: np.ndarray, cost: np.ndarray) -> float:
    """
    Transport cost between two measures on the nodes, by the Kantorovich linear programme.

    ``W1(mu, nu) = min sum_{x, y} pi(x, y) d(x, y)`` over all ``pi >= 0`` with
    ``sum_y pi(x, y) = mu(x)`` and ``sum_x pi(x, y) = nu(y)`` (Villani 2009, chapter 6). Only the
    nodes that carry mass enter the programme, which is solved with ``scipy.optimize.linprog``
    (the dual simplex of HiGHS) at its tightest feasibility tolerances, ``1e-10``.

    HiGHS is asked for one thread, because its worker threads outlive the call and the package forks a
    process pool for Ollivier-Ricci curvature. SciPy hands the option on with a warning, which is
    silenced here. A solver that already runs with more threads refuses the option, and the programme
    is then solved without it.
    """
    src, dst = np.flatnonzero(mu > 0), np.flatnonzero(nu > 0)
    n_src, n_dst = src.size, dst.size
    a_eq = np.zeros((n_src + n_dst, n_src * n_dst))
    for i in range(n_src):
        a_eq[i, i * n_dst : (i + 1) * n_dst] = 1.0
    for j in range(n_dst):
        a_eq[n_src + j, j::n_dst] = 1.0
    b_eq = np.concatenate([mu[src], nu[dst]])
    costs = cost[np.ix_(src, dst)].ravel()

    def solve(**extra: int):
        options: Any = {
            "primal_feasibility_tolerance": LP_TOLERANCE,
            "dual_feasibility_tolerance": LP_TOLERANCE,
            **extra,
        }
        return linprog(costs, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs-ds", options=options)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected", category=OptimizeWarning)
        result = solve(threads=1)
    if not result.success:
        result = solve()
    if not result.success or result.fun is None:
        raise RuntimeError(f"transport programme not solved: {result.message}")
    return float(result.fun)


def ollivier_ricci(
    lengths: np.ndarray,
    alpha: float = 0.5,
    base: float = math.e,
    exp_power: float = 0.0,
    denominator: str = "geodesic",
) -> np.ndarray:
    """
    Ollivier-Ricci curvature of every edge of a graph with edge lengths.

    ``kappa(x, y) = 1 - W1(m_x, m_y) / d(x, y)`` (Ollivier 2009, definition 3), where ``d`` is the
    shortest-path length (Ni et al. 2019), ``m_x`` is :func:`neighbour_measure` and ``W1`` is
    :func:`wasserstein_1` with ``d`` as the cost.

    Parameters
    ----------
    lengths : np.ndarray
        Symmetric ``(n, n)`` array of edge lengths, infinity where there is no edge (see
        :func:`edge_lengths`).
    alpha, base, exp_power : float
        Parameters of the masses (see :func:`neighbour_measure`).
    denominator : {"geodesic", "edge"}
        ``"geodesic"`` divides by the shortest-path length between the two ends, as the definition
        does. ``"edge"`` divides by the length of the edge itself, the convention of the
        GraphRicciCurvature library. The two agree on every edge that is a shortest path between
        its ends, which is every edge of an unweighted graph.

    Returns
    -------
    np.ndarray
        Symmetric ``(n, n)`` array holding the curvature of each edge, NaN where there is no edge.

    """
    if denominator not in DENOMINATORS:
        raise ValueError(f"denominator must be one of {DENOMINATORS}, got {denominator!r}")
    length = np.asarray(lengths, dtype=float)
    n = length.shape[0]
    dist = shortest_path_lengths(length)
    measures = [neighbour_measure(length, x, alpha, base, exp_power) for x in range(n)]
    curvature = np.full((n, n), np.nan)
    for u in range(n):
        for v in range(u + 1, n):
            if not np.isfinite(length[u, v]):
                continue
            separation = dist[u, v] if denominator == "geodesic" else length[u, v]
            curvature[u, v] = curvature[v, u] = 1.0 - wasserstein_1(measures[u], measures[v], dist) / separation
    return curvature


def complete_graph_curvature(lengths: np.ndarray, alpha: float = 0.5, denominator: str = "geodesic") -> np.ndarray:
    """
    Curvature of every edge of a complete graph with equal neighbour masses, in closed form.

    On ``K_n`` every node is a neighbour of every other, so ``m_x`` and ``m_y`` differ at ``x`` and
    ``y`` only, by ``delta = alpha - (1 - alpha) / (n - 1)``. Moving that mass between the two ends
    is optimal: ``W1 = |delta| d(x, y)``, and with ``d(x, y)`` in the denominator of Ollivier
    (2009) every edge has ``kappa = 1 - |delta|``. Dividing by the length of the edge gives
    ``1 - |delta| d(x, y) / l(x, y)`` instead.

    Returns
    -------
    np.ndarray
        Symmetric ``(n, n)`` array, NaN on the diagonal.

    """
    length = np.asarray(lengths, dtype=float)
    n = length.shape[0]
    delta = abs(alpha - (1.0 - alpha) / (n - 1))
    dist = shortest_path_lengths(length)
    curvature = np.full((n, n), np.nan)
    off_diagonal = ~np.eye(n, dtype=bool)
    separation = dist if denominator == "geodesic" else length
    curvature[off_diagonal] = 1.0 - delta * dist[off_diagonal] / separation[off_diagonal]
    return curvature


def product_coupling_curvature(lengths: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Curvature from the cost of one fixed transport plan in place of the optimal one.

    The plan moves the mass ``alpha`` from ``x`` to ``y`` and spreads the rest evenly from every
    neighbour of ``x`` to every neighbour of ``y``::

        cost(x, y) = alpha * d(x, y) + (1 - alpha) / (deg(x) deg(y)) * sum_{a ~ x} sum_{b ~ y} d(a, b)

    GraphRicciCurvature documents it as the average transportation distance (``method="ATD"``) and
    divides by the length of the edge. The plan is one admissible ``pi`` of
    :func:`wasserstein_1` for equal neighbour masses, so its cost cannot be below ``W1``.

    Returns
    -------
    np.ndarray
        Symmetric ``(n, n)`` array, NaN where there is no edge.

    """
    length = np.asarray(lengths, dtype=float)
    n = length.shape[0]
    dist = shortest_path_lengths(length)
    nbrs = [[j for j in range(n) if j != i and np.isfinite(length[i, j])] for i in range(n)]
    curvature = np.full((n, n), np.nan)
    for u in range(n):
        for v in nbrs[u]:
            spread = sum(dist[a, b] for a in nbrs[u] for b in nbrs[v]) / (len(nbrs[u]) * len(nbrs[v]))
            curvature[u, v] = 1.0 - (alpha * dist[u, v] + (1.0 - alpha) * spread) / length[u, v]
    return curvature
