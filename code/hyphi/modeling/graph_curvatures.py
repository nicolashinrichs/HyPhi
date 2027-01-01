"""
Discrete Ricci curvature of the edges of a graph.

Three curvatures: Forman-Ricci (``compute_frc``), augmented Forman-Ricci, which also counts triangles
(``compute_afrc``), and Ollivier-Ricci, which is defined by optimal transport and takes the most time
(``compute_orc``). The ``*_vec`` variants take a list of graphs, and ``extract_curvatures`` returns the
values of all edges. The ``GraphRicciCurvature`` library computes Forman and Ollivier curvature;
augmented Forman with area faces (the default) comes from the NumPy backend of :mod:`hyphi.backends`.

Gain invariance (see ``docs/gain-invariance.md``). With the defaults, every curvature here is
unchanged when all edge weights are multiplied by the same ``c > 0``: 1d Forman (unit node
weights), augmented Forman with ``face_weight="area"``, and Ollivier-Ricci with
``metric="inverse"`` and uniform walk masses (``exp_power=0``). Augmented Forman with
``face_weight="unit"`` and Ollivier-Ricci with ``metric="neglog"`` do depend on the gain.
"""

# %% Import
import math
import multiprocessing as mp
import numbers
import os
import threading
from types import SimpleNamespace

import GraphRicciCurvature.OllivierRicci as _grc_orc  # noqa: N813 (the module object)
import networkx as nx
import numpy as np
from GraphRicciCurvature.FormanRicci import FormanRicci
from GraphRicciCurvature.OllivierRicci import OllivierRicci

from hyphi.backends import forman_curvature


class _SerialPool:
    """In-process stand-in for the multiprocessing pool GraphRicciCurvature opens."""

    def __init__(self, processes=None):  # noqa: ARG002 (Pool signature)
        # GraphRicciCurvature memoises per-node results in module-level caches keyed by node index.
        # A fork pool starts each graph from the parent's empty caches; in one process they would
        # carry over to the next graph and return its predecessor's values, so clear them here.
        _grc_orc._get_single_node_neighbors_distributions.cache_clear()
        _grc_orc._source_target_shortest_path.cache_clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap_unordered(self, func, iterable, chunksize=None):  # noqa: ARG002 (Pool signature)
        return [func(x) for x in iterable]

    def close(self):
        pass

    def join(self):
        pass


def _use_serial_orc() -> bool:
    """Return True where Ollivier-Ricci must run in one process.

    GraphRicciCurvature always computes Ollivier-Ricci curvature in a 'fork' process pool, which
    Windows does not have. HYPHI_ORC_SERIAL=1 forces the one-process path on any platform.
    """
    return os.environ.get("HYPHI_ORC_SERIAL") == "1" or "fork" not in mp.get_all_start_methods()


if _use_serial_orc():
    setattr(  # noqa: B010 (a module attribute the type checker cannot see as replaceable)
        _grc_orc,
        "mp",
        SimpleNamespace(get_context=lambda _method=None: SimpleNamespace(Pool=_SerialPool), cpu_count=mp.cpu_count),
    )

# GraphRicciCurvature keeps the graph, its parameters and its per-node caches in module globals, so
# two Ollivier-Ricci computations must not overlap in one process. Every call of this package, here and
# in hyphi.modeling.curvatures, holds this lock.
_ORC_LOCK = threading.Lock()

# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def _grc_forman(frc: FormanRicci) -> nx.Graph:
    """Run GraphRicciCurvature's Forman loop and return its annotated graph.

    Its debug lines format node labels with ``%d``, which fails on names such as ``"Fz"``, so
    non-numeric labels are swapped for integers around the call and restored afterwards.
    """
    labels = list(frc.G)
    numeric = all(isinstance(n, numbers.Real) for n in labels)
    if not numeric:
        frc.G = nx.relabel_nodes(frc.G, {n: i for i, n in enumerate(labels)})
    try:
        frc.compute_ricci_curvature()
    except (ValueError, ZeroDivisionError) as exc:  # sqrt of a negative product, or a zero weight
        msg = (
            "compute_frc: all edge weights must be strictly positive and finite. Found a non-positive "
            "weight; apply abs and remove zero-coupling edges first (signed CCORR values must be made positive)."
        )
        raise ValueError(msg) from exc
    return frc.G if numeric else nx.relabel_nodes(frc.G, dict(enumerate(labels)))


def compute_frc(G: nx.Graph, method: str = "1d", face_weight: str = "area") -> nx.Graph:
    """
    Compute Forman-Ricci curvature on graph G.

    Parameters
    ----------
    G : nx.Graph
        Input graph. Self-loops are dropped.
    method : {"1d", "augmented"}
        FormanRicci method parameter (default "1d").
    face_weight : {"area", "unit"}
        Triangle weight for ``method="augmented"`` (ignored by ``"1d"``). ``"area"`` (default, new
        in 2.3.0) weights a triangle by ``(w_e w_a w_b)^(2/3)``; ``"unit"`` gives every triangle
        weight 1, the ``GraphRicciCurvature`` convention and the behaviour before 2.3.0. The two
        agree on binary graphs. ``"area"`` assumes unit node weights and strictly positive edge
        weights (see :func:`hyphi.backends.graph_to_arrays`).

    Returns
    -------
    nx.Graph
        Graph with 'formanCurvature' edge attribute (and the mean over incident edges as node attribute).

    Notes
    -----
    1d Forman with unit node weights and augmented Forman with area faces are invariant to a common
    gain ``w -> c * w`` on all edge weights; augmented Forman with unit faces is not (its face term
    grows as ``c^2``).

    """
    if method not in ("1d", "augmented"):
        # GraphRicciCurvature writes no curvature for an unknown method and reports nothing.
        raise ValueError(f"method must be '1d' or 'augmented', got {method!r}")
    frc = FormanRicci(_without_self_loops(G), method=method)
    if method != "augmented" or face_weight == "unit":
        return _grc_forman(frc)
    # Area faces: the NumPy kernel gives the edge values; node values follow the reference rule
    # (mean over incident edges, 0 for an isolated node).
    H = forman_curvature(frc.G, method="augmented", backend="numpy", annotate=True, face_weight=face_weight)
    for n in H.nodes():
        vals = [d["formanCurvature"] for d in H.adj[n].values()]
        H.nodes[n]["formanCurvature"] = float(np.mean(vals)) if vals else 0.0
    return H


def compute_frc_vec(list_of_graphs: list[nx.Graph], method: str = "1d", face_weight: str = "area") -> list[nx.Graph]:
    """Compute Forman-Ricci curvature on each graph of a list (see compute_frc)."""
    return [compute_frc(G, method=method, face_weight=face_weight) for G in list_of_graphs]


def get_orc(
    G: nx.Graph,
    alpha_val: float = 0.5,
    base_val: float = math.e,
    power_val: int = 0,
    method_val: str = "OTDSinkhornMix",
    metric: str = "inverse",
) -> nx.Graph:
    """Get Ollivier-Ricci curvature (edge weights mapped to transport lengths; see compute_orc)."""
    return compute_orc(G, alpha=alpha_val, base=base_val, exp_power=power_val, method=method_val, metric=metric)


def get_orc_vec(
    list_of_graphs: list[nx.Graph],
    alpha_val: float = 0.5,
    base_val: float = math.e,
    power_val: int = 0,
    method_val: str = "OTDSinkhornMix",
    metric: str = "inverse",
) -> list[nx.Graph]:
    """Compute Ollivier-Ricci curvature on each graph of a list (see compute_orc)."""
    return [get_orc(G, alpha_val, base_val, power_val, method_val=method_val, metric=metric) for G in list_of_graphs]


def extract_curvatures(G: nx.Graph, curvature: str = "formanCurvature") -> np.ndarray:
    """Extract curvatures from a graph G."""
    try:
        return np.array([ddict[curvature] for u, v, ddict in G.edges(data=True)])
    except KeyError:
        present = sorted({str(k) for _, _, ddict in G.edges(data=True) for k in ddict})
        msg = (
            f"an edge has no {curvature!r} attribute (edge attributes present: {present}). Forman-Ricci "
            "graphs carry 'formanCurvature' and Ollivier-Ricci graphs 'ricciCurvature'; pass curvature=..."
        )
        raise KeyError(msg) from None


def extract_curvatures_vec(list_of_graphs: list[nx.Graph], curvature: str = "formanCurvature"):
    """Extract the per-edge curvature array of each graph of a list (see extract_curvatures)."""
    return [extract_curvatures(G, curvature=curvature) for G in list_of_graphs]


def compute_afrc(G: nx.Graph, face_weight: str = "area") -> nx.Graph:
    """Compute augmented Forman-Ricci curvature on graph G (area faces by default; see compute_frc)."""
    return compute_frc(G, method="augmented", face_weight=face_weight)


def compute_afrc_vec(list_of_graphs: list[nx.Graph], face_weight: str = "area") -> list[nx.Graph]:
    """Compute augmented Forman-Ricci curvature on each graph of a list (see compute_frc)."""
    return compute_frc_vec(list_of_graphs, method="augmented", face_weight=face_weight)


# ---------------------
# Ollivier-Ricci Curvature
# ---------------------


def _without_self_loops(G: nx.Graph) -> nx.Graph:
    """Return G, or a copy without its self-loops if it has any.

    A self-loop (a node coupled to itself, e.g. the PLV diagonal) is not an interaction and would
    enter the node degrees and strengths that Forman and Ollivier-Ricci curvature use.
    """
    if nx.number_of_selfloops(G) == 0:
        return G
    H = G.copy()
    H.remove_edges_from(list(nx.selfloop_edges(H)))
    return H


# GraphRicciCurvature returns curvature 0 for any edge shorter than this (its EPSILON).
_GRC_MIN_LENGTH = 1e-7
# Smallest -log length HyPhi hands over: ten times the cut-off, so a weight at or above 1 (a binary
# graph, PLV = 1) still gets a curvature. Before 2.3.0 the floor was 1e-9, below the cut-off.
_NEGLOG_MIN_LENGTH = 1e-6


def _orc_distance_graph(G: nx.Graph, metric: str = "inverse") -> nx.Graph:
    """Map coupling-similarity edge weights to the transport length OllivierRicci consumes.

    GraphRicciCurvature treats the edge ``weight`` as a length in its optimal-transport
    shortest paths, so passing a raw coupling similarity (PLV, |CCorr|, ...) inverts the
    geometry: stronger coupling would read as farther apart.

    Parameters
    ----------
    metric : {"inverse", "neglog", "raw"}
        "inverse" (default, new in 2.3.0): length ``1 / w``. Weights must be positive and finite.
        "neglog" (the default of 2.2.0): length ``-log(w)``, with the weight clipped to
        ``[1e-6, 1]`` and the length floored at ``1e-6``, above GraphRicciCurvature's ``1e-7``
        cut-off (so weights of 1 give length ``1e-6``, not curvature 0 as in 2.2.0).
        "raw": G unchanged, the weight itself is the length (the behaviour before 2.2.0).
    """
    if metric == "raw":
        for u, v, d in G.edges(data=True):
            if d.get("weight", 1.0) < 0:
                # A negative length makes GraphRicciCurvature's shortest-path search run forever.
                raise ValueError(
                    f"metric='raw' needs non-negative edge weights; edge ({u!r}, {v!r}) has {d['weight']!r}."
                )
        return G
    if metric not in ("inverse", "neglog"):
        raise ValueError(f"metric must be 'inverse', 'neglog' or 'raw', got {metric!r}")
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        w = float(d.get("weight", 1.0))
        if metric == "inverse":
            if not (w > 0 and math.isfinite(w)):
                raise ValueError(
                    f"metric='inverse' needs positive finite edge weights; edge ({u!r}, {v!r}) has weight {w!r}. "
                    "Drop or rectify non-positive couplings first."
                )
            length = 1.0 / w
        else:
            length = max(-math.log(min(max(w, 1e-6), 1.0)), _NEGLOG_MIN_LENGTH)
        H.add_edge(u, v, weight=length)
    return H


def compute_orc(
    G: nx.Graph,
    alpha: float = 0.5,
    base: float = math.e,
    exp_power: float = 0,
    method: str = "OTDSinkhornMix",
    metric: str = "inverse",
) -> nx.Graph:
    """
    Compute Ollivier-Ricci curvature on graph G.

    Edge weights are coupling similarities; ``metric`` maps each to a transport length (stronger
    coupling is shorter) before GraphRicciCurvature computes ``kappa = 1 - W1(m_u, m_v) / l(u, v)``.
    ``W1`` is measured along shortest paths and ``l(u, v)`` is the length of the edge itself. Ollivier's
    definition divides by the shortest-path distance between the two ends; the two agree on every edge
    that is its own shortest path.

    Parameters
    ----------
    G : nx.Graph
        Input graph. Self-loops are dropped.
    alpha : float
        Laziness parameter in ``[0, 1]`` (mass kept at the node).
    base : float
        Base of the walk masses: neighbour ``x`` of ``u`` gets mass proportional to
        ``base ** -(l(u, x) ** exp_power)``, with ``l(u, x)`` the length of the edge to that neighbour.
    exp_power : float
        Exponent of the walk masses. The default 0 gives uniform masses over the neighbours. With
        another value, GraphRicciCurvature falls back to uniform masses at any node whose summed
        neighbour mass is below ``1e-7``; with ``1 / w`` lengths and ``exp_power=2`` that is a node
        whose strongest weight is below about 0.25.
    method : str
        Transport method of GraphRicciCurvature.
    metric : {"inverse", "neglog", "raw"}
        Similarity-to-length map: ``"inverse"`` (default, new in 2.3.0) ``1 / w``; ``"neglog"``
        (the 2.2.0 default) ``-log(w)``; ``"raw"`` the weight itself. See ``_orc_distance_graph``.
        ``"neglog"`` is meant for weights in ``(0, 1]``: a weight at or above 1 is clipped to length
        ``1e-6``. Such an edge can read a curvature of the order of ``-1e5`` when it shares a node with
        an edge of weight below 1, and weights that all exceed 1 collapse to one length.

    Returns
    -------
    nx.Graph
        Graph with 'ricciCurvature' edge attribute.

    Notes
    -----
    Gain invariance. With ``metric="inverse"`` a common gain ``w -> c * w`` divides every length
    by ``c``. If the walk masses do not depend on the lengths (``exp_power=0``, any ``base``; or
    ``base=1``), the transport cost and ``l(u, v)`` scale alike and the curvature is unchanged. This
    holds for the exact transport: ``method="OTD"``, and the default ``"OTDSinkhornMix"`` on every
    edge whose two endpoints do not both have 2000 or more neighbours (it switches to the
    regularised Sinkhorn solver only there). It also needs every length above GraphRicciCurvature's
    ``1e-7`` cut-off, that is all weights below ``1e7``. With ``exp_power != 0`` and ``base != 1`` the masses
    depend on the absolute lengths and invariance is lost. ``metric="neglog"`` adds ``-log(c)``
    to every length and is not gain-invariant.

    Complete graphs. With uniform walk masses every edge of a complete graph that is its own
    shortest path reads the same value, ``1 - |alpha - (1 - alpha) / (n - 1)|``, whatever its
    weight (see ``docs/gain-invariance.md``).

    Processes and threads. GraphRicciCurvature computes in a ``fork`` process pool; setting
    ``HYPHI_ORC_SERIAL=1`` before ``hyphi`` is imported runs it in one process (as on Windows). The
    library keeps its state in module globals, so calls from several threads run one after another.

    """
    G = _orc_distance_graph(_without_self_loops(G), metric)
    if G.number_of_edges() == 0:
        return G.copy()  # nothing to transport; GraphRicciCurvature's process pool rejects an empty edge list
    with _ORC_LOCK:
        orc = OllivierRicci(G, alpha=alpha, base=base, exp_power=exp_power, method=method)
        orc.compute_ricci_curvature()
    return orc.G


def compute_orc_vec(
    list_of_graphs: list[nx.Graph],
    alpha: float = 0.5,
    base: float = math.e,
    exp_power: float = 0,
    method: str = "OTDSinkhornMix",
    metric: str = "inverse",
) -> list[nx.Graph]:
    """Compute ORC on a list of graphs (see compute_orc)."""
    return [compute_orc(G, alpha, base, exp_power, method=method, metric=metric) for G in list_of_graphs]


def extract_curvature_matrices(list_of_graphs: list[nx.Graph], curvature: str = "formanCurvature") -> np.ndarray:
    """
    Extract curvature adjacency matrices from a list of curvature-annotated graphs.

    Parameters
    ----------
    list_of_graphs : list[nx.Graph]
        Graphs with curvature-edge attributes.
    curvature : str
        Name of the edge attribute to extract.

    Returns
    -------
    np.ndarray
        Array of shape (len(graphs), n_nodes, n_nodes).

    """
    matrices = []
    for G in list_of_graphs:
        mat, _ = nx.attr_matrix(G, edge_attr=curvature)
        matrices.append(np.asarray(mat))
    return np.array(matrices)


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
