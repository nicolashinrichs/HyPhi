"""
Ollivier-Ricci curvature of the package against an independent reference implementation.

The reference (``tests/reference/ollivier.py``) builds the neighbourhood masses and the shortest-path
lengths in plain NumPy and solves each transport problem as a linear programme. The package is
called for every edge-length metric, every transport method, several mass settings and both entry
points, on seeded random graphs that are binary or weighted and connected or disconnected.

Three kinds of weights are used. On ``binary`` graphs and on ``narrow`` graphs (weights in
[0.5, 0.7], so no length is more than twice another) every edge is a shortest path between its
ends, and the package is compared with the definition, which divides the transport cost by the
shortest-path length. On ``wide`` graphs (weights in [0.2, 0.95]) some edges are longer than a
detour. There the package is compared with the reference under the convention of the
GraphRicciCurvature library, which divides by the length of the edge itself, and a test marked as an
expected failure records that this differs from the definition.

Most tests run GraphRicciCurvature in this process, through the stand-in pool the package uses where
no ``fork`` start method exists. One test uses the default process pool. ``TOL = 1e-9`` is ten times
the feasibility tolerance of the linear programme.
"""

import math
import multiprocessing as mp
from functools import cache
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
from hyphi.modeling import graph_curvatures
from hyphi.modeling.graph_curvatures import compute_orc, compute_orc_vec, get_orc, get_orc_vec

from .reference import ollivier as ref
from .reference.cases import Tally, edge_values, random_weights, to_networkx

TOL = 1e-9
ORC = "ricciCurvature"
WEIGHT_RANGES = {"narrow": (0.5, 0.7), "wide": (0.2, 0.95)}
DENSITY = 0.6  # dense enough for triangles, so that the wide graphs have edges longer than a detour
# (alpha, base, exp_power): the default, no laziness, the masses of Ni et al. (2019), and another base.
MASSES = [(0.5, math.e, 0.0), (0.0, math.e, 0.0), (0.5, math.e, 2.0), (0.8, 2.0, 1.0)]
CASES = [(seed, connected) for seed in range(2) for connected in (True, False)]
CUT_OFF_MARGIN = 1e-6  # ten times the summed mass below which GraphRicciCurvature switches to equal masses
NEGLOG_FLOOR = 1e-6  # length the package gives a weight of 1 or more under the neglog metric
SINKHORN_SLACK = 1e-6  # stopping error of the regularised solver, in units of curvature
SINKHORN_GAP = 0.02  # largest loss of curvature to the regularisation on the graphs used here
MANY_NEIGHBOURS = 4  # stands in for the 2000 neighbours at which the default transport method changes


@pytest.fixture
def one_process(monkeypatch):
    """Run GraphRicciCurvature in this process, as the package does where there is no ``fork``."""
    library = graph_curvatures._grc_orc
    pool = SimpleNamespace(Pool=graph_curvatures._SerialPool)
    monkeypatch.setattr(library, "mp", SimpleNamespace(get_context=lambda _method=None: pool, cpu_count=mp.cpu_count))
    yield
    # The library memoises per-node results. Left in place, a process pool forked later in the same
    # session would inherit them and return the values of this graph for the next one.
    library._get_single_node_neighbors_distributions.cache_clear()
    library._source_target_shortest_path.cache_clear()


def _weights(kind, seed, connected):
    if kind == "binary":
        return random_weights(8 + seed, DENSITY, seed, connected=connected, weighted=False)
    low, high = WEIGHT_RANGES[kind]
    return random_weights(8 + seed, DENSITY, seed, low=low, high=high, connected=connected)


def _lengths(kind, seed, connected, metric):
    """Edge lengths of a test graph. A binary graph has equal lengths under every metric, taken as 1."""
    return ref.edge_lengths(_weights(kind, seed, connected), "raw" if kind == "binary" else metric)


@cache
def _reference(kind, seed, connected, metric, masses, denominator):
    return ref.ollivier_ricci(_lengths(kind, seed, connected, metric), *masses, denominator=denominator)


def _expected(kind, seed, connected, metric, masses, denominator=None):
    if denominator is None:
        denominator = "edge" if kind == "wide" else "geodesic"
    return _reference(kind, seed, connected, "raw" if kind == "binary" else metric, masses, denominator)


# --- the reference against closed forms -------------------------------------------------------------


def test_reference_transport_cost_on_a_line():
    """On the real line ``W1`` is the area between the two distribution functions (Vallender 1974)."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        points = np.sort(rng.uniform(0, 10, 7))
        mu, nu = rng.dirichlet(np.ones(7)), rng.dirichlet(np.ones(7))
        area = float(np.sum(np.abs(np.cumsum(mu - nu))[:-1] * np.diff(points)))
        assert ref.wasserstein_1(mu, nu, np.abs(points[:, None] - points[None, :])) == pytest.approx(area, abs=TOL)


def test_reference_shortest_paths_and_masses():
    """A weighted path adds its edge lengths, a long edge is bypassed, and the masses follow the formula."""
    lengths = np.full((4, 4), np.inf)
    np.fill_diagonal(lengths, 0.0)
    for (i, j), length in {(0, 1): 2.0, (1, 2): 0.5, (2, 3): 1.25, (0, 2): 4.0}.items():
        lengths[i, j] = lengths[j, i] = length
    dist = ref.shortest_path_lengths(lengths)
    assert dist[0, 3] == pytest.approx(3.75)
    assert dist[0, 2] == pytest.approx(2.5)  # the edge of length 4 is longer than the detour over node 1

    measure = ref.neighbour_measure(lengths, 2, alpha=0.4, base=math.e, exp_power=2.0)
    raw = np.exp(-(np.array([4.0, 0.5, 1.25]) ** 2))
    assert measure[[0, 1, 3]] == pytest.approx(0.6 * raw / raw.sum())
    assert measure[2] == pytest.approx(0.4)
    assert ref.neighbour_measure(lengths, 2, alpha=0.4)[[0, 1, 3]] == pytest.approx([0.2, 0.2, 0.2])


def test_reference_refuses_what_the_definition_does_not_cover():
    """A length must be positive, and the masses are a probability measure for ``alpha`` in [0, 1] only."""
    weights = _weights("narrow", 0, True)
    with pytest.raises(ValueError, match="not positive"):
        ref.edge_lengths(np.where(weights > 0, 1.0, 0.0), "neglog")  # -log(1) = 0
    for alpha in (-0.5, 1.5):
        with pytest.raises(ValueError, match="alpha"):
            ref.neighbour_measure(ref.edge_lengths(weights), 0, alpha=alpha)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.8])
@pytest.mark.parametrize("n", [4, 5, 8])
def test_reference_closed_form_on_a_complete_graph(n, alpha):
    """On ``K_n`` the two measures differ at the two ends only: ``kappa = 1 - |alpha - (1 - alpha) / (n - 1)|``."""
    lengths = ref.edge_lengths(np.ones((n, n)) - np.eye(n), "raw")
    expected = 1 - abs(alpha - (1 - alpha) / (n - 1))
    off_diagonal = ~np.eye(n, dtype=bool)
    assert np.allclose(ref.ollivier_ricci(lengths, alpha=alpha)[off_diagonal], expected, rtol=0, atol=TOL)
    assert np.allclose(ref.complete_graph_curvature(lengths, alpha)[off_diagonal], expected, rtol=0, atol=TOL)


def test_reference_closed_forms_on_a_cycle_a_tree_and_point_masses():
    """A long cycle is flat, a tree edge has ``-2 (1 - 1/d_x - 1/d_y)`` (Jost and Liu 2014), point masses give 0."""
    cycle = np.zeros((8, 8))
    for i in range(8):
        cycle[i, (i + 1) % 8] = cycle[(i + 1) % 8, i] = 1.0
    for alpha in (0.0, 0.5):
        assert np.allclose(
            ref.ollivier_ricci(ref.edge_lengths(cycle, "raw"), alpha=alpha)[cycle > 0], 0.0, rtol=0, atol=TOL
        )

    tree = np.zeros((6, 6))  # two adjacent nodes of degree 3, each with two leaves
    for i, j in [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)]:
        tree[i, j] = tree[j, i] = 1.0
    assert ref.ollivier_ricci(ref.edge_lengths(tree, "raw"), alpha=0.0)[0, 1] == pytest.approx(-2 / 3, abs=TOL)

    wide = _weights("wide", 0, True)
    assert np.allclose(ref.ollivier_ricci(ref.edge_lengths(wide), alpha=1.0)[wide > 0], 0.0, rtol=0, atol=TOL)


@pytest.mark.parametrize("metric", ref.METRICS)
def test_grid_has_edges_longer_than_a_detour_on_the_wide_graphs_only(metric):
    """The two denominators can differ on the wide graphs only, which is what the grid below relies on."""
    longer_than_detour = dict.fromkeys(("binary", "narrow", "wide"), 0)
    for kind in longer_than_detour:
        for seed, connected in CASES:
            lengths = _lengths(kind, seed, connected, metric)
            edges = np.isfinite(lengths) & ~np.eye(lengths.shape[0], dtype=bool)
            longer_than_detour[kind] += int((lengths[edges] > ref.shortest_path_lengths(lengths)[edges]).sum())
    assert longer_than_detour["binary"] == longer_than_detour["narrow"] == 0 < longer_than_detour["wide"]


@pytest.mark.parametrize("metric", ref.METRICS)
def test_grid_stays_above_the_mass_cut_off_of_the_library(metric):
    """GraphRicciCurvature uses equal masses below a summed mass of 1e-7 (see the expected failure below)."""
    for kind in ("binary", "narrow", "wide"):
        for seed, connected in CASES:
            lengths = _lengths(kind, seed, connected, metric)
            edges = np.isfinite(lengths) & ~np.eye(lengths.shape[0], dtype=bool)
            for _alpha, base, exp_power in MASSES:
                summed = np.where(edges, base ** -(np.where(edges, lengths, 0.0) ** exp_power), 0.0).sum(axis=1)
                assert summed[edges.any(axis=1)].min() > CUT_OFF_MARGIN


# --- the package against the reference -------------------------------------------------------------


@pytest.mark.parametrize("metric", ref.METRICS)
@pytest.mark.parametrize("kind", ["binary", "narrow", "wide"])
@pytest.mark.parametrize("masses", MASSES, ids=["default", "alpha0", "power2", "base2"])
@pytest.mark.usefixtures("one_process")
def test_package_matches_reference(metric, kind, masses, record_property):
    """Both exact transport methods and both entry points return the reference value on every edge."""
    alpha, base, exp_power = masses
    tally = Tally("ollivier_ricci")
    for seed, connected in CASES:
        graph = to_networkx(_weights(kind, seed, connected))
        expected = _expected(kind, seed, connected, metric, masses)
        for method in ("OTD", "OTDSinkhornMix"):
            annotated = compute_orc(graph, alpha=alpha, base=base, exp_power=exp_power, method=method, metric=metric)
            tally.edges(edge_values(annotated, ORC), expected)
        annotated = get_orc(graph, alpha, base, exp_power, method_val="OTD", metric=metric)
        tally.edges(edge_values(annotated, ORC), expected)
    assert tally.report(record_property) <= TOL


@pytest.mark.parametrize("metric", ref.METRICS)
@pytest.mark.parametrize("kind", ["narrow", "wide"])
@pytest.mark.usefixtures("one_process")
def test_complete_graph_follows_its_closed_form(metric, kind, record_property):
    """On an unthresholded graph the curvature is one constant on every edge that is a shortest path.

    The reference solves the transport problems and agrees with the closed form
    ``1 - |alpha - (1 - alpha) / (n - 1)| d(u, v) / l(u, v)``; the package returns the same values.
    """
    n = 8
    low, high = WEIGHT_RANGES[kind]
    weights = random_weights(n, 1.0, seed=4, low=low, high=high)
    lengths = ref.edge_lengths(weights, metric)
    tally = Tally("complete_graph_curvature")
    for alpha in (0.2, 0.5):
        closed = ref.complete_graph_curvature(lengths, alpha, denominator="edge")
        solved = ref.ollivier_ricci(lengths, alpha, denominator="edge")
        assert np.allclose(solved[weights > 0], closed[weights > 0], rtol=0, atol=TOL)
        got = edge_values(compute_orc(to_networkx(weights), alpha=alpha, method="OTD", metric=metric), ORC)
        tally.edges(got, closed)
        constant = 1 - abs(alpha - (1 - alpha) / (n - 1))
        if kind == "narrow":  # every edge is a shortest path: a single value on all 28 edges
            assert np.allclose(list(got.values()), constant, rtol=0, atol=TOL)
    assert tally.report(record_property) <= TOL


@pytest.mark.parametrize("metric", ref.METRICS)
@pytest.mark.usefixtures("one_process")
def test_graph_without_weight_attributes_counts_as_unweighted(metric, record_property):
    """Edges without a weight count as weight 1 under every metric."""
    tally = Tally("ollivier_ricci")
    for seed, connected in CASES:
        graph = to_networkx(_weights("binary", seed, connected), weight_attribute=False)
        got = edge_values(compute_orc(graph, method="OTD", metric=metric), ORC)
        tally.edges(got, _expected("binary", seed, connected, metric, MASSES[0]))
    assert tally.report(record_property) <= TOL


@pytest.mark.parametrize("metric", ref.METRICS)
@pytest.mark.usefixtures("one_process")
def test_self_loops_do_not_enter(metric, record_property):
    """A self-loop is dropped before the lengths are formed: the values are those of the graph without it.

    The self-loops here have weight 0, which has no length ``1 / w``, so a self-loop that reached
    the conversion to lengths would be an error under the default metric.
    """
    tally = Tally("ollivier_ricci")
    for seed, connected in CASES:
        graph = to_networkx(_weights("narrow", seed, connected))
        graph.add_weighted_edges_from((node, node, 0.0) for node in list(graph)[:3])
        expected = _expected("narrow", seed, connected, metric, MASSES[0])
        for annotated in (compute_orc(graph, method="OTD", metric=metric), get_orc(graph, metric=metric)):
            assert nx.number_of_selfloops(annotated) == 0
            tally.edges(edge_values(annotated, ORC), expected)
    assert tally.report(record_property) <= TOL


@pytest.mark.parametrize(
    ("weight", "inverse_length", "neglog_length"),
    [
        pytest.param(None, 1.0, NEGLOG_FLOOR, id="no-weight"),
        pytest.param(1.0, 1.0, NEGLOG_FLOOR, id="weight-1"),
        pytest.param(3.0, 1 / 3, NEGLOG_FLOOR, id="weight-3"),
        pytest.param(1e-9, 1e9, -math.log(1e-6), id="weight-1e-9"),
    ],
)
@pytest.mark.usefixtures("one_process")
def test_lengths_of_missing_large_and_tiny_weights_are_as_documented(
    weight, inverse_length, neglog_length, record_property
):
    """A missing weight counts as 1; the neglog metric clips a weight to [1e-6, 1] and floors the length at 1e-6.

    One edge of a weighted graph gets the weight in question, and the reference is given the
    documented length of that edge. (The floor makes a weight of 1 or more a very short edge
    next to ordinary ones, with a curvature of about ``-W1 / 1e-6`` on it.)
    """
    weights = _weights("narrow", 0, True)
    i, j = (int(k[0]) for k in np.nonzero(np.triu(weights, 1)))
    graph = to_networkx(weights)
    if weight is None:
        del graph[i][j]["weight"]
    else:
        graph[i][j]["weight"] = weight
    tally = Tally("ollivier_ricci")
    for metric, length in (("inverse", inverse_length), ("neglog", neglog_length)):
        lengths = ref.edge_lengths(weights, metric)
        lengths[i, j] = lengths[j, i] = length
        expected = ref.ollivier_ricci(lengths, denominator="edge")
        tally.edges(edge_values(compute_orc(graph, method="OTD", metric=metric), ORC), expected)
    assert tally.report(record_property) <= TOL


@pytest.mark.usefixtures("one_process")
def test_list_functions_follow_the_single_graph_functions(record_property):
    """``compute_orc_vec`` and ``get_orc_vec`` return the reference values graph by graph."""
    graphs = [to_networkx(_weights("wide", seed, connected)) for seed, connected in CASES]
    tally = Tally("ollivier_ricci")
    for annotated in (compute_orc_vec(graphs, method="OTD", metric="neglog"), get_orc_vec(graphs, metric="neglog")):
        for (seed, connected), graph in zip(CASES, annotated, strict=True):
            tally.edges(edge_values(graph, ORC), _expected("wide", seed, connected, "neglog", MASSES[0]))
    assert tally.report(record_property) <= TOL


def test_default_process_pool_gives_the_reference_values(record_property):
    """The default path (a process pool where ``fork`` exists) returns the same values."""
    tally = Tally("ollivier_ricci")
    for kind in ("narrow", "wide"):
        annotated = compute_orc(to_networkx(_weights(kind, 0, True)))
        tally.edges(edge_values(annotated, ORC), _expected(kind, 0, True, "inverse", MASSES[0]))
    assert tally.report(record_property) <= TOL


@pytest.mark.parametrize("alpha", [0.0, 0.5])
@pytest.mark.usefixtures("one_process")
def test_average_transport_is_the_product_coupling_and_never_above_the_exact_value(alpha, record_property):
    """``method="ATD"`` is the cost of one admissible plan, so its curvature is at most the exact one."""
    tally = Tally("product_coupling_curvature")
    for kind in ("binary", "wide"):
        for seed, connected in CASES:
            lengths = _lengths(kind, seed, connected, "inverse")
            graph = to_networkx(_weights(kind, seed, connected))
            got = edge_values(compute_orc(graph, alpha=alpha, method="ATD"), ORC)
            tally.edges(got, ref.product_coupling_curvature(lengths, alpha))
            exact = _expected(kind, seed, connected, "inverse", (alpha, math.e, 0.0), denominator="edge")
            assert all(value <= exact[edge] + TOL for edge, value in got.items())
    assert tally.report(record_property) <= TOL


@pytest.mark.usefixtures("one_process")
def test_sinkhorn_transport_is_never_above_the_exact_value():
    """The regularised plan is admissible up to its stopping error, so its cost cannot be below ``W1``.

    The regularisation constant of GraphRicciCurvature (0.1) is fixed, so the size of the gap depends
    on the lengths; on these graphs it stays below 0.02.
    """
    for kind in ("binary", "narrow"):
        got = edge_values(compute_orc(to_networkx(_weights(kind, 0, True)), method="Sinkhorn"), ORC)
        exact = _expected(kind, 0, True, "inverse", MASSES[0], denominator="edge")
        gaps = np.array([exact[edge] - value for edge, value in got.items()])
        assert gaps.min() > -SINKHORN_SLACK
        assert gaps.max() < SINKHORN_GAP


@pytest.mark.usefixtures("one_process")
def test_default_transport_is_exact_unless_both_ends_have_many_neighbours(monkeypatch):
    """``OTDSinkhornMix`` uses the regularised solver on an edge only if both ends have many neighbours.

    The library draws the line at 2000 neighbours. With the line lowered to 4, the edges of a small
    graph fall on both sides of it: the value is the regularised one where both ends have 4 or more
    neighbours, and the exact one everywhere else.
    """
    monkeypatch.setattr(graph_curvatures._grc_orc, "_OTDSinkhorn_threshold", MANY_NEIGHBOURS)
    weights = _weights("narrow", 0, True)
    graph = to_networkx(weights)
    degree = (weights > 0).sum(axis=1)
    mixed = edge_values(compute_orc(graph), ORC)
    exact = edge_values(compute_orc(graph, method="OTD"), ORC)
    regularised = edge_values(compute_orc(graph, method="Sinkhorn"), ORC)
    many = {edge for edge in mixed if min(degree[edge[0]], degree[edge[1]]) >= MANY_NEIGHBOURS}
    assert 0 < len(many) < len(mixed)
    assert all(mixed[edge] == (regularised if edge in many else exact)[edge] for edge in mixed)
    assert all(regularised[edge] != exact[edge] for edge in many)


# --- where the package and the definition differ ----------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="GraphRicciCurvature divides the transport cost by the length of the edge, the definition "
    "(Ollivier 2009; Ni et al. 2019) by the shortest-path length between its ends",
)
@pytest.mark.parametrize("metric", ref.METRICS)
@pytest.mark.usefixtures("one_process")
def test_curvature_divides_by_the_distance_between_the_ends(metric):
    """On an edge that is longer than a detour the package value is above the defined one."""
    tally = Tally("ollivier_ricci")
    for seed, connected in CASES:
        annotated = compute_orc(to_networkx(_weights("wide", seed, connected)), method="OTD", metric=metric)
        tally.edges(edge_values(annotated, ORC), _expected("wide", seed, connected, metric, MASSES[0], "geodesic"))
    assert tally.worst <= TOL


@pytest.mark.xfail(
    strict=True,
    reason="With all mass kept at the node the definition gives 0 on every edge, the package gives "
    "1 - d(u, v) / length(u, v) on an edge that is longer than a detour",
)
@pytest.mark.usefixtures("one_process")
def test_point_masses_give_zero_curvature():
    """Smallest example: a triangle whose long edge (length 5) is bypassed by a path of length 4.5."""
    weights = np.zeros((3, 3))
    for (i, j), w in {(0, 1): 0.5, (0, 2): 0.4, (1, 2): 0.2}.items():
        weights[i, j] = weights[j, i] = w
    got = edge_values(compute_orc(to_networkx(weights), alpha=1.0, method="OTD"), ORC)
    assert got == pytest.approx(dict.fromkeys(got, 0.0), abs=TOL)


@pytest.mark.xfail(
    strict=True,
    reason="GraphRicciCurvature replaces the masses of a node by equal masses when their sum before "
    "normalisation is below 1e-7, which with 1 / w lengths and exp_power=2 is any node whose strongest weight "
    "is below about 0.25",
)
@pytest.mark.usefixtures("one_process")
def test_masses_follow_the_lengths_for_weak_couplings():
    """With ``exp_power=2`` the masses are ``exp(-length^2)`` up to normalisation, however small."""
    weights = random_weights(8, 0.5, seed=0, low=0.05, high=0.24)
    expected = ref.ollivier_ricci(ref.edge_lengths(weights), exp_power=2.0, denominator="edge")
    tally = Tally("ollivier_ricci")
    tally.edges(edge_values(compute_orc(to_networkx(weights), exp_power=2.0, method="OTD"), ORC), expected)
    assert tally.worst <= TOL


@pytest.mark.xfail(
    strict=True,
    reason="alpha outside [0, 1] gives negative masses, which are no probability measure; the package "
    "hands them to the transport solver and returns 1.0 on every edge",
)
@pytest.mark.filterwarnings("ignore:Problem infeasible:UserWarning")
@pytest.mark.parametrize("alpha", [-0.5, 1.5])
@pytest.mark.usefixtures("one_process")
def test_alpha_outside_the_unit_interval_is_refused(alpha):
    """The share of mass kept at the node is a probability; another value is an error."""
    with pytest.raises(ValueError, match="alpha"):
        compute_orc(to_networkx(_weights("narrow", 0, True)), alpha=alpha, method="OTD")


def test_graph_without_edges_has_no_curvature_values():
    """No edge, no value: the annotated graph is returned with its nodes and nothing else."""
    graph = to_networkx(np.zeros((4, 4)))
    annotated = compute_orc(graph)
    assert annotated.number_of_nodes() == graph.number_of_nodes()
    assert annotated.number_of_edges() == 0
