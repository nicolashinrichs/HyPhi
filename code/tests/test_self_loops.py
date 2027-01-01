"""Self-loops (a node coupled to itself, e.g. the PLV diagonal) must not change curvature."""

import networkx as nx
import numpy as np

from hyphi.modeling.graph_curvatures import compute_frc, compute_orc, extract_curvatures
from hyphi.modeling.windowing import sliding_window_plv


def _pair():
    g = nx.Graph()
    g.add_weighted_edges_from([(0, 1, 0.9), (1, 2, 0.5), (2, 3, 0.7), (3, 0, 0.4), (0, 2, 0.3)])
    h = g.copy()
    h.add_weighted_edges_from([(n, n, 1.0) for n in h.nodes])
    return g, h


def test_sliding_window_plv_has_no_self_loops():
    rng = np.random.default_rng(0)
    graphs = sliding_window_plv(rng.uniform(0, 2 * np.pi, (6, 100)), 20, 10)
    assert all(nx.number_of_selfloops(G) == 0 for G in graphs)


def test_forman_ignores_self_loops():
    g, h = _pair()
    for method in ("1d", "augmented"):
        a = extract_curvatures(compute_frc(g, method=method))
        b = extract_curvatures(compute_frc(h, method=method))
        np.testing.assert_allclose(np.sort(a), np.sort(b))


def test_ollivier_ignores_self_loops():
    """The package drops the self-loops itself: the loop of weight 0 has no length 1 / w and would raise."""
    g, h = _pair()
    nx.set_edge_attributes(h, {(0, 0): 0.0}, "weight")
    a = extract_curvatures(compute_orc(g, method="OTD"), "ricciCurvature")
    b = extract_curvatures(compute_orc(h, method="OTD"), "ricciCurvature")
    np.testing.assert_allclose(np.sort(a), np.sort(b), rtol=0, atol=1e-9)


def test_input_graph_is_not_modified():
    _, h = _pair()
    compute_frc(h)
    assert nx.number_of_selfloops(h) == 4
