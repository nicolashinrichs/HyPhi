"""Curvature entry points with node names, empty graphs and wrong arguments."""

import threading

import networkx as nx
import numpy as np
import pytest
from hyphi.modeling.curvatures import compute_curvature_graph, compute_ricci_curvature, ricci_flow
from hyphi.modeling.entropies import entropy_kozachenko
from hyphi.modeling.graph_curvatures import (
    _ORC_LOCK,
    _grc_orc,
    _orc_distance_graph,
    compute_frc,
    compute_orc,
    extract_curvatures,
    get_orc,
)


def _weighted(n=30, p=0.3, seed=0):
    g = nx.gnp_random_graph(n, p, seed=seed)
    rng = np.random.default_rng(seed)
    for u, v in g.edges():
        g[u][v]["weight"] = float(rng.uniform(0.05, 0.95))
    return g


@pytest.mark.parametrize("label", [lambda i: f"ch{i}", lambda i: ("A", i), lambda i: i if i % 2 else f"x{i}"])
@pytest.mark.parametrize(("method", "face_weight"), [("1d", "area"), ("augmented", "unit")])
def test_frc_accepts_non_numeric_node_labels(label, method, face_weight):
    """Channel names give the same edges, order, edge values and node values as integer labels."""
    g = _weighted()
    named = nx.relabel_nodes(g, {i: label(i) for i in g})
    ref = compute_frc(g, method=method, face_weight=face_weight)
    out = compute_frc(named, method=method, face_weight=face_weight)
    assert list(out.nodes()) == [label(i) for i in ref.nodes()]
    assert list(out.edges(data=True)) == [(label(u), label(v), d) for u, v, d in ref.edges(data=True)]
    assert dict(out.nodes(data=True)) == {label(n): d for n, d in ref.nodes(data=True)}
    assert "formanCurvature" not in next(iter(named.edges(data=True)))[2]  # the input is not annotated


@pytest.mark.parametrize("method", ["1D", "aug", "2d"])
def test_frc_rejects_an_unknown_method(method):
    with pytest.raises(ValueError, match="method must be '1d' or 'augmented'"):
        compute_frc(_weighted(), method=method)


@pytest.mark.parametrize("weights", [(0.5, -0.2, 0.4), (0.5, 0.0, 0.4)])
def test_frc_1d_names_the_weight_problem(weights):
    """A negative or a zero weight raises a ValueError that names the weights."""
    g = nx.Graph()
    g.add_weighted_edges_from([(0, 1, weights[0]), (1, 2, weights[1]), (0, 2, weights[2])])
    with pytest.raises(ValueError, match="strictly positive"):
        compute_frc(g, method="1d")


@pytest.mark.parametrize("fn", [compute_orc, get_orc])
@pytest.mark.parametrize("metric", ["inverse", "neglog", "raw"])
def test_orc_on_a_graph_without_edges_returns_it(fn, metric):
    g = nx.empty_graph(3)
    out = fn(g, metric=metric)
    assert out is not g
    assert list(out.nodes()) == [0, 1, 2]
    assert out.number_of_edges() == 0
    assert fn(nx.Graph(), metric=metric).number_of_nodes() == 0


def test_orc_raw_rejects_a_negative_weight():
    """A negative length is refused: the shortest-path search of GraphRicciCurvature would not end."""
    g = nx.Graph()
    g.add_weighted_edges_from([(0, 1, 0.5), (1, 2, -0.2), (0, 2, 0.4), (2, 3, 0.3)])
    with pytest.raises(ValueError, match="non-negative"):
        _orc_distance_graph(g, "raw")  # the helper alone, which cannot hang


def test_orc_from_two_threads_matches_one_thread():
    """GraphRicciCurvature keeps its state in module globals; overlapping calls must not mix graphs."""
    graphs = [_weighted(40, 0.2, seed) for seed in (1, 2)]
    expected = [extract_curvatures(compute_orc(g, method="OTD"), "ricciCurvature") for g in graphs]
    for _ in range(2):
        got: dict[int, np.ndarray] = {}

        def run(i):
            got[i] = extract_curvatures(compute_orc(graphs[i], method="OTD"), "ricciCurvature")  # noqa: B023

        threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for i in range(2):
            np.testing.assert_array_equal(got[i], expected[i])


@pytest.mark.parametrize(
    "run_orc",
    [
        lambda g: compute_orc(g, method="OTD"),
        lambda g: compute_ricci_curvature(nx.to_numpy_array(g), threshold=1.0),
        compute_curvature_graph,
        lambda g: ricci_flow(g, iteration=1),
    ],
    ids=["compute_orc", "compute_ricci_curvature", "compute_curvature_graph", "ricci_flow"],
)
def test_every_ollivier_ricci_run_holds_the_lock(run_orc, monkeypatch):
    """The lock is held each time GraphRicciCurvature writes its module globals, whichever function asks."""
    held = []
    library_run = _grc_orc._compute_ricci_curvature_edges

    def spy(*args, **kwargs):
        held.append(_ORC_LOCK.locked())
        return library_run(*args, **kwargs)

    monkeypatch.setattr(_grc_orc, "_compute_ricci_curvature_edges", spy)
    run_orc(_weighted(12, 0.5))
    assert held
    assert all(held)


def test_extract_curvatures_names_the_missing_attribute():
    orc = compute_orc(nx.karate_club_graph(), method="OTD")
    with pytest.raises(KeyError, match=r"no 'formanCurvature' attribute.*ricciCurvature"):
        extract_curvatures(orc)
    with pytest.raises(KeyError, match="ricciCurvature"):
        entropy_kozachenko(orc)
    assert np.isfinite(entropy_kozachenko(orc, curvature="ricciCurvature"))
