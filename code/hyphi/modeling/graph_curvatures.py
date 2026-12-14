"""
Discrete Ricci curvature on connectivity graphs.

Computes edge-wise discrete Ricci curvature, the distinctive geometric layer of HyPhi.
Three notions are provided, trading fidelity for cost: Forman-Ricci (``compute_frc``, the
cheap combinatorial default), Augmented Forman-Ricci (``compute_afrc``, with triangle
corrections), and Ollivier-Ricci (``compute_orc``, defined via optimal transport and the
most faithful but expensive). The ``*_vec`` variants apply a notion across a list of graphs
(for example the sliding-window graph series), and ``extract_curvatures`` collapses a
curvature-annotated graph to its distribution. Forman and Ollivier curvature are computed
through the ``GraphRicciCurvature`` library; augmented Forman with area faces (the default)
through the NumPy kernel of :mod:`hyphi.backends`.

Gain invariance (see ``docs/gain-invariance.md``). With the defaults, every curvature here is
unchanged when all edge weights are multiplied by the same ``c > 0``: 1d Forman (unit node
weights), augmented Forman with ``face_weight="area"``, and Ollivier-Ricci with
``metric="inverse"`` and uniform walk masses (``exp_power=0``). Augmented Forman with
``face_weight="unit"`` and Ollivier-Ricci with ``metric="neglog"`` do depend on the gain.
"""

# %% Import
import math
import multiprocessing as mp
import os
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

# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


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
    frc = FormanRicci(_without_self_loops(G), method=method)
    if method != "augmented" or face_weight == "unit":
        frc.compute_ricci_curvature()
        return frc.G
    # Area faces: the NumPy kernel gives the edge values; node values follow the reference rule
    # (mean over incident edges, 0 for an isolated node).
    H = forman_curvature(frc.G, method="augmented", backend="numpy", annotate=True, face_weight=face_weight)
    for n in H.nodes():
        vals = [d["formanCurvature"] for d in H.adj[n].values()]
        H.nodes[n]["formanCurvature"] = float(np.mean(vals)) if vals else 0.0
    return H


def compute_frc_vec(list_of_graphs: list[nx.Graph], method: str = "1d", face_weight: str = "area") -> list[nx.Graph]:
    """Get Forman-Ricci curvatures as a vector for a list of graphs."""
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
    G = _orc_distance_graph(_without_self_loops(G), metric)
    # Initialize Ollivier-Ricci Curvature class
    orc = OllivierRicci(G, alpha=alpha_val, base=base_val, exp_power=power_val, method=method_val)
    # Compute the Ollivier-Ricci curvature
    orc.compute_ricci_curvature()
    # Return updated graph with curvature property on edges
    return orc.G


def get_orc_vec(
    list_of_graphs: list[nx.Graph],
    alpha_val: float = 0.5,
    base_val: float = math.e,
    power_val: int = 0,
    method_val: str = "OTDSinkhornMix",
    metric: str = "inverse",
) -> list[nx.Graph]:
    """Get Ollivier-Ricci curvatures as a vector for a list of graphs."""
    return [get_orc(G, alpha_val, base_val, power_val, method_val=method_val, metric=metric) for G in list_of_graphs]


def extract_curvatures(G: nx.Graph, curvature: str = "formanCurvature") -> np.ndarray:
    """Extract curvatures from a graph G."""
    return np.array([ddict[curvature] for u, v, ddict in G.edges(data=True)])


def extract_curvatures_vec(list_of_graphs: list[nx.Graph], curvature: str = "formanCurvature"):
    """Extract curvatures from a graph G as a vector for a list of graphs."""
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
    coupling is shorter) before GraphRicciCurvature computes ``kappa = 1 - W1(m_u, m_v) / d(u, v)``.

    Parameters
    ----------
    G : nx.Graph
        Input graph. Self-loops are dropped.
    alpha : float
        Laziness parameter (mass kept at the node).
    base : float
        Base of the walk masses: neighbour ``x`` of ``u`` gets mass proportional to
        ``base ** -(d(u, x) ** exp_power)``.
    exp_power : float
        Exponent of the walk masses. The default 0 gives uniform masses over the neighbours.
    method : str
        Transport method of GraphRicciCurvature.
    metric : {"inverse", "neglog", "raw"}
        Similarity-to-length map: ``"inverse"`` (default, new in 2.3.0) ``1 / w``; ``"neglog"``
        (the 2.2.0 default) ``-log(w)``; ``"raw"`` the weight itself. See ``_orc_distance_graph``.

    Returns
    -------
    nx.Graph
        Graph with 'ricciCurvature' edge attribute.

    Notes
    -----
    Gain invariance. With ``metric="inverse"`` a common gain ``w -> c * w`` divides every length
    by ``c``. If the walk masses do not depend on the lengths (``exp_power=0``, any ``base``; or
    ``base=1``), the transport cost and ``d(u, v)`` scale alike and the curvature is unchanged. This
    holds for the exact transport: ``method="OTD"``, and the default ``"OTDSinkhornMix"`` on every
    edge whose two endpoints do not both have 2000 or more neighbours (it switches to the
    regularised Sinkhorn solver only there). It also needs every length above GraphRicciCurvature's
    ``1e-7`` cut-off, that is all weights below ``1e7``. With ``exp_power != 0`` and ``base != 1`` the masses
    depend on the absolute lengths and invariance is lost. ``metric="neglog"`` adds ``-log(c)``
    to every length and is not gain-invariant.

    """
    G = _orc_distance_graph(_without_self_loops(G), metric)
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

    This centralizes the duplicated `nx.attr_matrix` logic from
    HyperCCORRFRC.py, HyperCCORRAugFRC.py, and KuramotoFRC.py.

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
