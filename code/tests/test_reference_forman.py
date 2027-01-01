"""
Forman-Ricci curvature of the package against an independent reference implementation.

The reference (``tests/reference/forman.py``) evaluates the published formula edge by edge in plain
Python. The package is called through every entry point that computes Forman-Ricci curvature, over
seeded random graphs that are weighted or unweighted and connected or disconnected. Values are
compared edge by edge. The two sides agree to a few 1e-15 in relative terms; ``TOL = 1e-12`` leaves
room for another summation order.
"""

import networkx as nx
import numpy as np
import pytest
from hyphi import backends
from hyphi.modeling.curvatures import compute_forman_curvature
from hyphi.modeling.graph_curvatures import (
    compute_afrc,
    compute_afrc_vec,
    compute_frc,
    compute_frc_vec,
    extract_curvature_matrices,
    extract_curvatures,
    extract_curvatures_vec,
)
from hyphi.simulation.interbrain_noise import augmented_forman

from .reference import forman as ref
from .reference.cases import Tally, edge_values, random_weights, to_networkx

TOL = 1e-12
FORMAN = "formanCurvature"
BOUND_WITHOUT_FACES = 2.0  # F(e) = 2 minus positive terms, for unit node weights

# 32 graphs of 9 to 15 nodes: 8 seeds, connected or not, weighted or not.
GRAPHS = [
    random_weights(9 + seed % 7, 0.35, seed, connected=connected, weighted=weighted)
    for seed in range(8)
    for connected in (True, False)
    for weighted in (True, False)
]


def _compute_frc(method, face_weight):
    return lambda graph, _weights: edge_values(compute_frc(graph, method=method, face_weight=face_weight), FORMAN)


def _compute_afrc(face_weight):
    return lambda graph, _weights: edge_values(compute_afrc(graph, face_weight=face_weight), FORMAN)


def _backend(name, method, face_weight):
    def run(graph, _weights):
        annotated = backends.forman_curvature(graph, method, backend=name, annotate=True, face_weight=face_weight)
        return edge_values(annotated, FORMAN)

    return run


def _backend_array(name, method, face_weight):
    """Per-edge array of the dispatcher, which follows ``graph.edges()`` order."""

    def run(graph, _weights):
        curvature = backends.forman_curvature(graph, method, backend=name, face_weight=face_weight)
        return {(min(u, v), max(u, v)): float(k) for (u, v), k in zip(graph.edges(), curvature, strict=True)}

    return run


def _matrix(face_weight):
    def run(_graph, weights):
        ei, ej, curvature = augmented_forman(weights, face_weight)
        return {(int(i), int(j)): float(k) for i, j, k in zip(ei, ej, curvature, strict=True)}

    return run


def _distance_helper(face_weight):
    """``compute_forman_curvature`` drops entries above its threshold; 2 keeps every edge."""
    return lambda _graph, weights: edge_values(compute_forman_curvature(weights, 2.0, face_weight)[1], FORMAN)


# (entry point, face weight of the reference: None is the graph without faces)
ENTRY_POINTS = [
    pytest.param(_compute_frc("1d", "area"), None, id="compute_frc-1d"),
    pytest.param(_compute_frc("augmented", "unit"), "unit", id="compute_frc-augmented-unit"),
    pytest.param(_compute_frc("augmented", "area"), "area", id="compute_frc-augmented-area"),
    pytest.param(_compute_afrc("unit"), "unit", id="compute_afrc-unit"),
    pytest.param(_compute_afrc("area"), "area", id="compute_afrc-area"),
    pytest.param(_backend("numpy", "1d", "area"), None, id="backend-numpy-1d"),
    pytest.param(_backend("numpy", "augmented", "unit"), "unit", id="backend-numpy-augmented-unit"),
    pytest.param(_backend("numpy", "augmented", "area"), "area", id="backend-numpy-augmented-area"),
    pytest.param(_backend("networkx", "1d", "area"), None, id="backend-networkx-1d"),
    pytest.param(_backend("networkx", "augmented", "unit"), "unit", id="backend-networkx-augmented-unit"),
    pytest.param(_backend("networkx", "augmented", "area"), "area", id="backend-networkx-augmented-area"),
    pytest.param(_backend_array("numpy", "1d", "area"), None, id="backend-array-1d"),
    pytest.param(_backend_array("numpy", "augmented", "area"), "area", id="backend-array-augmented-area"),
    pytest.param(_matrix("unit"), "unit", id="augmented_forman-unit"),
    pytest.param(_matrix("area"), "area", id="augmented_forman-area"),
    pytest.param(_distance_helper("unit"), "unit", id="compute_forman_curvature-unit"),
    pytest.param(_distance_helper("area"), "area", id="compute_forman_curvature-area"),
]


# --- the reference against closed forms -------------------------------------------------------------


@pytest.mark.parametrize("n", [3, 4, 7])
def test_reference_closed_forms_on_unweighted_graphs(n):
    """Complete graph, cycle and star: degrees and triangle counts give the curvature by hand."""
    complete = np.ones((n, n)) - np.eye(n)
    off_diagonal = ~np.eye(n, dtype=bool)
    assert np.allclose(ref.forman_ricci(complete)[off_diagonal], 4 - 2 * (n - 1), atol=TOL)
    assert np.allclose(ref.forman_ricci(complete, "unit")[off_diagonal], 4 - 2 * (n - 1) + 3 * (n - 2), atol=TOL)

    cycle = np.zeros((n + 3, n + 3))  # at least six nodes, so no triangle
    for i in range(n + 3):
        cycle[i, (i + 1) % (n + 3)] = cycle[(i + 1) % (n + 3), i] = 1.0
    for face_weight in (None, "unit", "area"):
        assert np.allclose(ref.forman_ricci(cycle, face_weight)[cycle > 0], 0.0, atol=TOL)

    star = np.zeros((n + 1, n + 1))
    star[0, 1:] = star[1:, 0] = 1.0
    assert np.allclose(ref.forman_ricci(star)[star > 0], 4 - n - 1, atol=TOL)


def test_reference_closed_forms_on_a_weighted_triangle():
    """Triangle with weights 8, 1 and 27: each edge has one face and no parallel edge."""
    weights = np.zeros((3, 3))
    for (i, j), w in {(0, 1): 8.0, (1, 2): 1.0, (0, 2): 27.0}.items():
        weights[i, j] = weights[j, i] = w
    plain, unit, area = (ref.forman_ricci(weights, face_weight) for face_weight in (None, "unit", "area"))
    for (i, j), (a, b) in {(0, 1): (1.0, 27.0), (1, 2): (8.0, 27.0), (0, 2): (8.0, 1.0)}.items():
        w = weights[i, j]
        assert plain[i, j] == pytest.approx(2 - np.sqrt(w / a) - np.sqrt(w / b), abs=TOL)
        assert unit[i, j] == pytest.approx(w**2 + 2, abs=TOL)
        assert area[i, j] == pytest.approx(w**2 / (w * a * b) ** (2 / 3) + 2, abs=TOL)
    assert area[0, 1] == pytest.approx(16 / 9 + 2, abs=TOL)
    assert area[1, 2] == pytest.approx(1 / 36 + 2, abs=TOL)
    assert area[0, 2] == pytest.approx(81 / 4 + 2, abs=TOL)


def test_reference_unit_faces_on_a_weighted_complete_graph():
    """On a complete graph every other edge at either end shares a triangle: ``F = 2 + (n - 2) w_e^2``."""
    weights = random_weights(7, 1.0, seed=3)
    off_diagonal = ~np.eye(7, dtype=bool)
    assert np.allclose(ref.forman_ricci(weights, "unit")[off_diagonal], 2 + 5 * weights[off_diagonal] ** 2, atol=TOL)


def test_reference_general_formula_reduces_to_the_unweighted_forms():
    """With all weights 1 the general formula gives ``4 - deg - deg`` and ``4 - deg - deg + 3 m``."""
    tally = Tally("forman_unweighted")
    for weights in GRAPHS:
        adjacency = (weights > 0).astype(float)
        edges = np.triu(adjacency, 1) > 0
        for face_weight, closed in ((None, ref.forman_unweighted), ("unit", ref.forman_augmented_unweighted)):
            got, expected = ref.forman_ricci(adjacency, face_weight)[edges], closed(adjacency)[edges]
            for g, e in zip(got, expected, strict=True):
                tally.scalar(g, e)
        assert np.array_equal(ref.forman_ricci(adjacency, "area")[edges], ref.forman_ricci(adjacency, "unit")[edges])
    assert tally.worst <= TOL


def test_reference_curvature_without_faces_is_at_most_two():
    """With unit node weights ``F(e)`` is 2 minus a sum of positive terms, whatever the positive weights are."""
    for weights in GRAPHS:
        assert np.nanmax(ref.forman_ricci(weights)) <= BOUND_WITHOUT_FACES


# --- the package against the reference -------------------------------------------------------------


@pytest.mark.parametrize(("entry_point", "face_weight"), ENTRY_POINTS)
def test_package_matches_reference(entry_point, face_weight, record_property):
    """Every entry point returns the reference value on every edge of every graph."""
    tally = Tally("forman_ricci")
    for weights in GRAPHS:
        tally.edges(entry_point(to_networkx(weights), weights), ref.forman_ricci(weights, face_weight))
    assert tally.report(record_property) <= TOL


@pytest.mark.parametrize("method", ["1d", "augmented"])
@pytest.mark.parametrize("face_weight", ["unit", "area"])
def test_graph_without_weight_attributes_counts_as_unweighted(method, face_weight, record_property):
    """Edges without a weight count as weight 1, and the closed unweighted forms apply."""
    closed = ref.forman_unweighted if method == "1d" else ref.forman_augmented_unweighted
    tally = Tally(closed.__name__)
    for weights in GRAPHS:
        graph = to_networkx(weights, weight_attribute=False)
        tally.edges(edge_values(compute_frc(graph, method=method, face_weight=face_weight), FORMAN), closed(weights))
        tally.edges(_backend("numpy", method, face_weight)(graph, weights), closed(weights))
    assert tally.report(record_property) <= TOL


@pytest.mark.parametrize(("method", "face_weight"), [("1d", None), ("augmented", "unit")])
def test_node_weights_enter_as_in_the_formula(method, face_weight, record_property):
    """The two paths that accept node weights use them as ``w_v`` of the published formula."""
    tally = Tally("forman_ricci")
    for seed, weights in enumerate(GRAPHS[:8]):
        node_weights = np.random.default_rng(seed).uniform(0.5, 2.0, weights.shape[0])
        graph = to_networkx(weights)
        nx.set_node_attributes(graph, dict(enumerate(node_weights.tolist())), "weight")
        got = edge_values(compute_frc(graph, method=method, face_weight="unit"), FORMAN)
        tally.edges(got, ref.forman_ricci(weights, face_weight, node_weights))
    assert tally.report(record_property) <= TOL


def test_area_faces_refuse_node_weights():
    """Area faces are defined with unit node weights; another node weight is an error, as documented."""
    graph = to_networkx(GRAPHS[0])
    graph.nodes[0]["weight"] = 2.0
    with pytest.raises(ValueError, match="non-unit node weights"):
        compute_afrc(graph)


@pytest.mark.parametrize("face_weight", ["unit", "area"])
def test_node_curvature_is_the_mean_over_incident_edges(face_weight, record_property):
    """The node attribute is the mean curvature of the incident edges, and 0 for an isolated node."""
    tally = Tally("forman_ricci")
    for weights in GRAPHS:
        expected = ref.forman_ricci(weights, face_weight)
        annotated = compute_afrc(to_networkx(weights), face_weight=face_weight)
        for node in range(weights.shape[0]):
            incident = expected[node][~np.isnan(expected[node])]
            tally.scalar(annotated.nodes[node][FORMAN], incident.mean() if incident.size else 0.0)
    assert tally.report(record_property) <= TOL


def test_self_loops_do_not_enter(record_property):
    """A self-loop is no edge of the complex: the values are those of the graph without it."""
    settings = (("1d", "area", None), ("augmented", "unit", "unit"), ("augmented", "area", "area"))
    tally = Tally("forman_ricci")
    for weights in GRAPHS[:8]:
        graph = to_networkx(weights)
        graph.add_weighted_edges_from((node, node, 1.0) for node in list(graph))
        for method, face_weight, reference_faces in settings:
            annotated = compute_frc(graph, method=method, face_weight=face_weight)
            assert nx.number_of_selfloops(annotated) == 0
            tally.edges(edge_values(annotated, FORMAN), ref.forman_ricci(weights, reference_faces))
    assert tally.report(record_property) <= TOL


def test_list_functions_and_extraction_follow_the_single_graph_functions(record_property):
    """The ``*_vec`` functions and the extraction helpers return the same values in edge order."""
    series = GRAPHS[:6]
    graphs = [to_networkx(weights) for weights in series]
    tally = Tally("forman_ricci")
    for annotated, face_weight in (
        (compute_frc_vec(graphs), None),
        (compute_frc_vec(graphs, method="augmented", face_weight="unit"), "unit"),
        (compute_afrc_vec(graphs), "area"),
        (compute_afrc_vec(graphs, face_weight="unit"), "unit"),
    ):
        expected = [ref.forman_ricci(weights, face_weight) for weights in series]
        for graph, reference, extracted in zip(annotated, expected, extract_curvatures_vec(annotated), strict=True):
            tally.edges(edge_values(graph, FORMAN), reference)
            assert np.array_equal(extracted, extract_curvatures(graph))
            assert np.allclose(extracted, [reference[u, v] for u, v in graph.edges()], rtol=TOL, atol=TOL)
    same_size = [to_networkx(random_weights(8, 0.5, seed)) for seed in range(3)]
    matrices = extract_curvature_matrices(compute_afrc_vec(same_size))
    for seed, matrix in enumerate(matrices):
        reference = ref.forman_ricci(random_weights(8, 0.5, seed), "area")
        assert np.allclose(matrix, np.nan_to_num(reference), rtol=TOL, atol=TOL)
    assert tally.report(record_property) <= TOL


# --- where the package and the definition differ ----------------------------------------------------

UNCHECKED_WEIGHTS = pytest.mark.xfail(
    strict=True,
    reason="compute_frc with method='1d' or face_weight='unit' hands the weights to GraphRicciCurvature "
    "unchecked; with every weight negative it returns values above 2, which the formula cannot give",
)


@pytest.mark.parametrize(
    ("method", "face_weight"),
    [
        pytest.param("1d", "area", marks=UNCHECKED_WEIGHTS, id="1d"),
        pytest.param("augmented", "unit", marks=UNCHECKED_WEIGHTS, id="augmented-unit"),
        pytest.param("augmented", "area", id="augmented-area"),
    ],
)
def test_negative_weights_are_refused(method, face_weight):
    """The formula takes square roots of weights and is defined for positive weights; others are an error."""
    graph = to_networkx(GRAPHS[0])
    for _u, _v, data in graph.edges(data=True):
        data["weight"] = -data["weight"]
    with pytest.raises(ValueError, match="positive"):
        compute_frc(graph, method=method, face_weight=face_weight)
