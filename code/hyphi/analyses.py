"""
From connectivity matrices to graphs, curvature and entropy.

Years: 2026
"""

# %% Import
from typing import Any

import networkx as nx
import numpy as np

from .modeling.entropies import DEFAULT_ENTROPY_METHOD, get_estimator
from .modeling.graph_curvatures import compute_frc_vec

# %% Set global vars & paths >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
# A single connectivity matrix (one window) is a 2D array.
_SINGLE_WINDOW_NDIM = 2


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


# ========================== #
# Sliding Window Graph Build #
# ========================== #


def build_sliding_window_graphs(connectivity_matrix: np.ndarray) -> list[nx.Graph]:
    """
    Convert a 3D or 2D connectivity array into a list of NetworkX graphs.

    Parameters
    ----------
    connectivity_matrix : np.ndarray
        Connectivity of shape ``(windows, nodes, nodes)`` or ``(nodes, nodes)``. A 2D
        array is treated as a single window.

    Returns
    -------
    list[nx.Graph]
        One weighted graph per window, with edge weights set to the absolute values
        of the connectivity matrix entries.

    Notes
    -----
    The graphs are complete: every nonzero entry is an edge, at any coupling level. A common
    gain on all entries leaves the edge set alone, so the default curvatures (1d Forman,
    area-face augmented Forman, inverse-length Ollivier-Ricci) do not change, while neglog
    Ollivier-Ricci, unit-face augmented Forman and Laplacian eigenvalues do. Thresholding with an
    absolute cut-off (``prune_graph_by_weight``) makes the edge set depend on the coupling level;
    a proportional (fixed-density) threshold does not. See ``docs/gain-invariance.md``.

    A non-zero diagonal stays in the graphs as self-loops, which the curvature functions drop.
    :func:`hyphi.modeling.windowing.build_graphs_from_matrices` keeps the sign of the entries, leaves
    the diagonal out and takes a sequence of matrices only.

    """
    connectivity_matrix = np.asarray(connectivity_matrix)
    if connectivity_matrix.ndim not in (_SINGLE_WINDOW_NDIM, _SINGLE_WINDOW_NDIM + 1):
        raise ValueError(
            f"connectivity must be (nodes, nodes) or (windows, nodes, nodes), got shape {connectivity_matrix.shape}."
        )
    if connectivity_matrix.ndim == _SINGLE_WINDOW_NDIM:
        connectivity_matrix = connectivity_matrix[np.newaxis, :, :]

    graphs = []
    for window in range(connectivity_matrix.shape[0]):
        # Graph curvature often expects absolute connectivity values
        w_mat = np.abs(connectivity_matrix[window, :, :])
        G = nx.from_numpy_array(w_mat)
        graphs.append(G)

    return graphs


# ================= #
# Density & Entropy #
# ================= #


def compute_windowed_curvatures(graphs: list[nx.Graph], method: str = "1d") -> list[nx.Graph]:
    """
    Compute windowed curvatures for a list of graphs.

    Convenience pipeline for FRC.
    """
    return compute_frc_vec(graphs, method=method)


def compute_entropy(graphs: list[nx.Graph], method: str = DEFAULT_ENTROPY_METHOD) -> np.ndarray:
    """
    Compute the curvature-distribution entropy of each graph.

    Parameters
    ----------
    graphs : list[nx.Graph]
        Curvature-annotated graphs.
    method : str
        Name of the entropy estimator to use; any key of
        ``hyphi.modeling.entropies.ESTIMATORS`` (for example ``"vasicek"``, ``"kde"``,
        ``"kozachenko"``, ``"renyi"``, ``"tsallis"``). Defaults to the registry default.

    Returns
    -------
    np.ndarray
        One entropy value per graph.

    """
    estimator = get_estimator(method)
    return np.array([estimator(g) for g in graphs])


# ========================== #
# Network diagnostic helpers #
# ========================== #


def remove_self_loops_copy(G: nx.Graph) -> nx.Graph:
    """
    Return a copy of ``G`` with all self-loops removed.

    The input graph is not changed.
    """
    H = G.copy()
    H.remove_edges_from(nx.selfloop_edges(H))
    return H


def prune_graph_by_weight(
    G: nx.Graph,
    threshold: float,
    keep_all_nodes: bool = False,
) -> nx.Graph:
    """
    Drop edges whose ``"weight"`` attribute is below ``threshold``.

    Parameters
    ----------
    G : nx.Graph
        Weighted graph.
    threshold : float
        Edges with ``data["weight"] < threshold`` are dropped; edges at the
        threshold are kept (``>=``). An edge without a ``"weight"`` attribute counts
        as weight 0 here. ``compute_afrc`` with area faces and ``compute_orc`` with
        ``"inverse"`` or ``"neglog"`` lengths read a missing weight as 1, and
        ``compute_frc(method="1d")``, ``compute_afrc(face_weight="unit")`` and
        ``compute_orc(metric="raw")`` raise ``KeyError: 'weight'`` unless no edge of
        the graph has a weight.
    keep_all_nodes : bool
        If True, all original nodes are carried over even when they end up
        isolated.  If False (default), isolates resulting from pruning are
        implicitly omitted (only endpoints of surviving edges remain).

    Returns
    -------
    nx.Graph
        New graph of the same class as ``G``.

    Notes
    -----
    This is an absolute threshold: which edges survive depends on the overall coupling level, so
    the pruned graph (and any curvature on it) changes when all weights are multiplied by a common
    gain. For a gain-free graph keep a fixed share of the strongest edges instead (a proportional
    threshold, e.g. ``hyphi.simulation.interbrain_noise.proportional_threshold``). See
    ``docs/gain-invariance.md``.

    """
    H_pruned = G.__class__()
    if keep_all_nodes:
        H_pruned.add_nodes_from(G.nodes(data=True))
    for u, v, data in G.edges(data=True):
        if data.get("weight", 0) >= threshold:
            H_pruned.add_edge(u, v, **data)
    return H_pruned


def summarize_network(
    G: nx.Graph,
    show_n: int = 10,
    title: str = "Summary of network",
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Compute descriptive statistics of a (possibly weighted) graph.

    Node and edge counts, weight distribution, top and bottom nodes by degree, self-loops, isolates,
    components and clustering.

    Parameters
    ----------
    G : nx.Graph
        Input graph.
    show_n : int
        Length of "top/bottom N" lists included in the summary.
    title : str
        Heading printed in verbose mode.
    verbose : bool
        If True, pretty-print the summary.  The return value is always the
        full summary dict.

    Returns
    -------
    dict
        Keys include ``directed``, ``n_nodes``, ``n_edges``, ``density``,
        ``weight_stats``, ``is_complete``, ``top_degree``, ``bottom_degree``,
        ``top_weighted_degree``, ``n_self_loops``, ``n_isolates``,
        ``connected``, ``n_components``, ``largest_component_size``,
        ``component_sizes`` (first ``show_n``), and for undirected graphs
        ``top_triangles``, ``avg_clustering_unweighted``, ``avg_clustering_weighted``.

    """
    n = G.number_of_nodes()
    m = G.number_of_edges()
    summary: dict[str, Any] = {
        "title": title,
        "directed": G.is_directed(),
        "n_nodes": n,
        "n_edges": m,
        "density": nx.density(G),
    }

    weights = nx.get_edge_attributes(G, "weight")
    weight_values = np.array(list(weights.values()))
    if len(weight_values) > 0:
        summary["weight_stats"] = {
            "count": len(weight_values),
            "min": float(weight_values.min()),
            "max": float(weight_values.max()),
            "mean": float(weight_values.mean()),
            "median": float(np.median(weight_values)),
        }
    else:
        summary["weight_stats"] = None

    deg = dict(G.degree())
    strength = dict(G.degree(weight="weight"))
    is_complete = nx.number_of_selfloops(G) == 0 and m == n * (n - 1) // 2
    summary["is_complete"] = bool(is_complete)
    summary["top_degree"] = sorted(deg.items(), key=lambda x: x[1], reverse=True)[:show_n]
    summary["bottom_degree"] = sorted(deg.items(), key=lambda x: x[1])[:show_n]
    summary["top_weighted_degree"] = sorted(strength.items(), key=lambda x: x[1], reverse=True)[:show_n]

    summary["n_self_loops"] = int(nx.number_of_selfloops(G))
    summary["first_self_loops"] = list(nx.selfloop_edges(G, data=True))[:show_n]
    isolates = list(nx.isolates(G))
    summary["n_isolates"] = len(isolates)
    summary["first_isolates"] = isolates[:show_n]

    if n > 0:
        if G.is_directed():
            summary["connected"] = bool(nx.is_weakly_connected(G))
            comps = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
        else:
            summary["connected"] = bool(nx.is_connected(G))
            comps = sorted(nx.connected_components(G), key=len, reverse=True)
        summary["n_components"] = len(comps)
        summary["largest_component_size"] = len(comps[0])
        summary["component_sizes"] = [len(c) for c in comps[:show_n]]
    else:
        summary["connected"] = False
        summary["n_components"] = 0
        summary["largest_component_size"] = 0
        summary["component_sizes"] = []

    if not G.is_directed():
        tri = nx.triangles(G)
        summary["top_triangles"] = sorted(tri.items(), key=lambda x: x[1], reverse=True)[:show_n]
        summary["avg_clustering_unweighted"] = float(nx.average_clustering(G))
        summary["avg_clustering_weighted"] = float(nx.average_clustering(G, weight="weight"))

    if verbose:
        _print_summary(summary, show_n=show_n)
    return summary


def _print_summary(s: dict[str, Any], show_n: int) -> None:
    """Pretty-print a summary dict produced by :func:`summarize_network`."""
    print(s["title"])
    print()
    print(f"directed? {s['directed']}")
    print(f"nodes: {s['n_nodes']}")
    print(f"edges: {s['n_edges']}")
    print(f"density: {s['density']}")

    ws = s["weight_stats"]
    if ws is not None:
        print(f"\nNumber of weighted edges: {ws['count']}")
        print(f"min weight: {ws['min']}")
        print(f"max weight: {ws['max']}")
        print(f"mean weight: {ws['mean']}")
        print(f"median weight: {ws['median']}")
    else:
        print("\nNo edge weights found.")

    print(f"\ncomplete graph? {s['is_complete']}")
    if s["is_complete"]:
        print("This is a complete graph: every node is connected to every other node.")
    else:
        print(f"\nTop {show_n} nodes by degree:")
        print(s["top_degree"])
        print(f"\nBottom {show_n} nodes by degree:")
        print(s["bottom_degree"])
    print(f"\nTop {show_n} nodes by weighted degree:")
    print(s["top_weighted_degree"])

    print(f"\nnumber of self-loops: {s['n_self_loops']}")
    print(f"self-loops (first {show_n}): {s['first_self_loops']}")
    print(f"number of isolates: {s['n_isolates']}")
    print(f"first isolates ({show_n}): {s['first_isolates']}")

    if s["n_nodes"] > 0:
        label = "weakly connected?" if s["directed"] else "connected?"
        print(f"\n{label} {s['connected']}")
        print(f"number of connected components: {s['n_components']}")
        print(f"largest component size: {s['largest_component_size']}")
        print(f"first {show_n} component sizes: {s['component_sizes']}")

    if not s["directed"] and "top_triangles" in s:
        print(f"\nTop {show_n} nodes by triangle count:")
        print(s["top_triangles"])
        print(f"average clustering (unweighted): {s['avg_clustering_unweighted']}")
        print(f"average clustering (weighted): {s['avg_clustering_weighted']}")


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
