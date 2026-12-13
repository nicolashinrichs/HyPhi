"""
Discrete Ricci curvature on connectivity graphs.

Computes edge-wise discrete Ricci curvature, the distinctive geometric layer of HyPhi.
Three notions are provided, trading fidelity for cost: Forman-Ricci (``compute_frc``, the
cheap combinatorial default), Augmented Forman-Ricci (``compute_afrc``, with triangle
corrections), and Ollivier-Ricci (``compute_orc``, defined via optimal transport and the
most faithful but expensive). The ``*_vec`` variants apply a notion across a list of graphs
(for example the sliding-window graph series), and ``extract_curvatures`` collapses a
curvature-annotated graph to its distribution. Forman and Ollivier curvature are computed
through the ``GraphRicciCurvature`` library.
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


class _SerialPool:
    """In-process stand-in for the multiprocessing pool GraphRicciCurvature opens."""

    def __init__(self, processes=None):
        pass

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


def compute_frc(G: nx.Graph, method: str = "1d") -> nx.Graph:
    """
    Compute Forman-Ricci curvature on graph G.

    Parameters
    ----------
    G : nx.Graph
        Input graph.
    method : str
        FormanRicci method parameter (default "1d").

    Returns
    -------
    nx.Graph
        Graph with 'formanCurvature' edge attribute.

    """
    frc = FormanRicci(_without_self_loops(G), method=method)
    frc.compute_ricci_curvature()
    return frc.G


def compute_frc_vec(list_of_graphs: list[nx.Graph], method: str = "1d") -> list[nx.Graph]:
    """Get Forman-Ricci curvatures as a vector for a list of graphs."""
    return [compute_frc(G, method=method) for G in list_of_graphs]


def get_orc(
    G: nx.Graph,
    alpha_val: float = 0.5,
    base_val: float = math.e,
    power_val: int = 0,
    method_val: str = "OTDSinkhornMix",
    metric: str = "neglog",
) -> nx.Graph:
    """Get Ollivier-Ricci curvature (edge weights mapped to -log distances; see _orc_distance_graph)."""
    # Map coupling similarity -> transport distance (dist = -log(w)) before ORC.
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
) -> list[nx.Graph]:
    """Get Ollivier-Ricci curvatures as a vector for a list of graphs."""
    return [get_orc(G, alpha_val, base_val, power_val, method_val=method_val) for G in list_of_graphs]


def extract_curvatures(G: nx.Graph, curvature: str = "formanCurvature") -> np.ndarray:
    """Extract curvatures from a graph G."""
    return np.array([ddict[curvature] for u, v, ddict in G.edges(data=True)])


def extract_curvatures_vec(list_of_graphs: list[nx.Graph], curvature: str = "formanCurvature"):
    """Extract curvatures from a graph G as a vector for a list of graphs."""
    return [extract_curvatures(G, curvature=curvature) for G in list_of_graphs]


def compute_afrc(G: nx.Graph) -> nx.Graph:
    """Compute Augmented Forman-Ricci curvature on graph G."""
    return compute_frc(G, method="augmented")


def compute_afrc_vec(list_of_graphs: list[nx.Graph]) -> list[nx.Graph]:
    """Compute AFRC on a list of graphs for a list of graphs."""
    return compute_frc_vec(list_of_graphs, method="augmented")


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


def _orc_distance_graph(G: nx.Graph, metric: str = "neglog") -> nx.Graph:
    """Map coupling-similarity edge weights to the transport distance OllivierRicci consumes.

    GraphRicciCurvature treats the edge ``weight`` as a distance in its optimal-transport
    shortest paths, so passing a raw coupling similarity (PLV, |CCorr|, ...) inverts the
    geometry: stronger coupling would read as farther apart. This maps each weight to
    ``dist = -log(w)``, with the weight clipped to [1e-6, 1 - 1e-9] and the distance floored
    at 1e-9.

    Parameters
    ----------
    metric : {"neglog", "raw"}
        "neglog" (default) returns a copy of G with each weight replaced by its -log distance;
        "raw" returns G unchanged (the behaviour of versions before 2.2.0).
    """
    if metric == "raw":
        return G
    if metric != "neglog":
        raise ValueError(f"metric must be 'neglog' or 'raw', got {metric!r}")
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        w = float(d.get("weight", 0.0))
        w = min(max(w, 1e-6), 1.0 - 1e-9)
        H.add_edge(u, v, weight=max(-math.log(w), 1e-9))
    return H


def compute_orc(
    G: nx.Graph,
    alpha: float = 0.5,
    base: float = math.e,
    exp_power: float = 0,
    method: str = "OTDSinkhornMix",
    metric: str = "neglog",
) -> nx.Graph:
    """
    Compute Ollivier-Ricci curvature on graph G.

    Parameters
    ----------
    G : nx.Graph
        Input graph.
    alpha : float
        Laziness parameter.
    base : float
        Base for the ORC computation.
    exp_power : float
        Exponent power.
    method : str
        ORC method.

    Returns
    -------
    nx.Graph
        Graph with 'ricciCurvature' edge attribute.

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
) -> list[nx.Graph]:
    """Compute ORC on a list of graphs."""
    return [compute_orc(G, alpha, base, exp_power, method=method) for G in list_of_graphs]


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
