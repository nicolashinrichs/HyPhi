"""
Known answers for the curvature and entropy read-outs.

Closed forms on small graphs, analytic entropies of standard distributions, a seeded trace of the
default pipeline, and invariance under node relabelling. Every expected value is written out.
"""

import math
import re
import tomllib
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from hyphi import backends
from hyphi.analyses import compute_entropy
from hyphi.main import demo_connectivity, run_pipeline
from hyphi.modeling.entropies import (
    _CONTENTLESS_ENTROPY,
    DEFAULT_ENTROPY_METHOD,
    ESTIMATORS,
    _dither,
    entropy_histogram,
    entropy_kozachenko,
    entropy_renyi,
    entropy_von_neumann,
    get_quantiles,
    vec_entropy,
)
from hyphi.modeling.graph_curvatures import (
    _orc_distance_graph,
    compute_afrc,
    compute_afrc_vec,
    compute_frc,
    compute_frc_vec,
    compute_orc,
    compute_orc_vec,
    extract_curvature_matrices,
    extract_curvatures,
    get_orc,
    get_orc_vec,
)
from hyphi.modeling.windowing import compute_plv_matrix, compute_plv_pair, sliding_window_plv
from hyphi.stats import _permutation_p_value, cohens_d
from scipy.stats import differential_entropy

CURVATURE_ESTIMATORS = tuple(n for n in ESTIMATORS if n not in {"kde", "von_neumann"})
TRIANGLE = [(0, 1, 8.0), (1, 2, 1.0), (0, 2, 27.0)]
_REPO = Path(__file__).resolve().parents[2]


def _triangle():
    g = nx.Graph()
    g.add_weighted_edges_from(TRIANGLE)
    return g


def _graph_with_curvatures(values):
    g = nx.path_graph(len(values) + 1)
    for (u, v), x in zip(g.edges(), values, strict=True):
        g[u][v]["formanCurvature"] = float(x)
    return g


def _weighted_ws(n=24, k=6, p=0.3, seed=0):
    g = nx.watts_strogatz_graph(n, k, p, seed=seed)
    rng = np.random.default_rng(seed)
    for u, v in g.edges():
        g[u][v]["weight"] = float(rng.uniform(0.05, 0.95))
    return g


def _relabelled(g, seed):
    """The same graph under a random node relabelling, with its edges inserted in another order."""
    rng = np.random.default_rng(seed)
    nodes = list(g.nodes())
    perm = rng.permutation(len(nodes))
    mapping = {n: int(perm[i]) for i, n in enumerate(nodes)}
    h = nx.Graph()
    h.add_nodes_from(sorted(mapping.values()))
    edges = [(mapping[u], mapping[v], d) for u, v, d in g.edges(data=True)]
    h.add_edges_from([edges[i] for i in rng.permutation(len(edges))])
    return h, mapping


# --- Forman-Ricci: closed forms ---------------------------------------------------------------------


def test_afrc_area_face_closed_form_on_a_weighted_triangle():
    """One triangle, no other neighbours: F = w_e^(4/3) * (w_a w_b)^(-2/3) + 2."""
    expected = {(0, 1): 16 / 9 + 2, (1, 2): 1 / 36 + 2, (0, 2): 81 / 4 + 2}
    g = _triangle()
    annotated = compute_afrc(g)
    per_edge = backends.forman_curvature(g, "augmented", backend="numpy")  # in g.edges() order
    for i, (u, v) in enumerate(g.edges()):
        assert annotated[u][v]["formanCurvature"] == pytest.approx(expected[u, v], rel=1e-12)
        assert per_edge[i] == pytest.approx(expected[u, v], rel=1e-12)


def test_afrc_unit_face_closed_form_on_a_weighted_triangle():
    """Unit faces on the same triangle: F = w_e^2 + 2."""
    annotated = compute_afrc(_triangle(), face_weight="unit")
    for u, v, w in TRIANGLE:
        assert annotated[u][v]["formanCurvature"] == pytest.approx(w * w + 2, rel=1e-12)


def test_frc_1d_closed_form_on_a_weighted_triangle():
    """1d Forman on a weighted triangle: F = 2 - sqrt(w_e / w_a) - sqrt(w_e / w_b)."""
    annotated = compute_frc(_triangle(), method="1d")
    weights = {frozenset((u, v)): w for u, v, w in TRIANGLE}
    for u, v, w_e in TRIANGLE:
        others = [w for edge, w in weights.items() if edge != frozenset((u, v))]
        expected = 2 - sum(math.sqrt(w_e / w) for w in others)
        assert annotated[u][v]["formanCurvature"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("face_weight", ["area", "unit"])
def test_afrc_known_answers_on_k5_and_c10(face_weight):
    """K5: three triangles per edge and no other neighbour, so 3 + 2. C10: no triangle, so 2 - 2."""
    np.testing.assert_allclose(extract_curvatures(compute_afrc(nx.complete_graph(5), face_weight=face_weight)), 5.0)
    np.testing.assert_allclose(extract_curvatures(compute_afrc(nx.cycle_graph(10), face_weight=face_weight)), 0.0)


def test_extract_curvature_matrices_values():
    """1d Forman on K5 is -4 on every edge: the matrix is checked by value, not only by shape."""
    mats = extract_curvature_matrices(compute_frc_vec([nx.complete_graph(5)]))
    assert mats.shape == (1, 5, 5)
    np.testing.assert_allclose(mats[0], -4.0 * (1 - np.eye(5)))


def test_vec_variants_match_the_single_graph_functions():
    """The list versions return what the single-graph functions return, graph by graph."""
    series = [_weighted_ws(n=12, k=4, seed=s) for s in range(3)]
    for got, g in zip(compute_afrc_vec(series), series, strict=True):
        np.testing.assert_array_equal(extract_curvatures(got), extract_curvatures(compute_afrc(g)))
    unit = compute_frc_vec(series, method="augmented", face_weight="unit")
    for got, g in zip(unit, series, strict=True):
        np.testing.assert_array_equal(extract_curvatures(got), extract_curvatures(compute_afrc(g, face_weight="unit")))


# --- Ollivier-Ricci: closed forms and wrappers ------------------------------------------------------


@pytest.mark.parametrize(("n", "alpha"), [(4, 0.5), (5, 0.5), (8, 0.5), (5, 0.2), (5, 0.8)])
@pytest.mark.parametrize("metric", ["inverse", "neglog", "raw"])
def test_orc_closed_form_on_a_complete_graph(n, alpha, metric):
    """K_n with equal weights and laziness alpha: kappa = 1 - |alpha - (1 - alpha) / (n - 1)|."""
    orc = compute_orc(nx.complete_graph(n), alpha=alpha, method="OTD", metric=metric)
    expected = 1 - abs(alpha - (1 - alpha) / (n - 1))
    np.testing.assert_allclose(extract_curvatures(orc, "ricciCurvature"), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize(("low", "high"), [(0.3, 0.6), (0.05, 0.95)])
def test_orc_closed_form_on_a_weighted_complete_graph(low, high):
    """
    Complete graph, uniform walk masses: the two neighbourhood measures differ at the two ends of
    the edge only, so kappa = 1 - |alpha - (1 - alpha) / (n - 1)| * d(u, v) / l(u, v), with l the
    length of the edge and d the shortest-path distance between its ends. With weights within a
    factor of two every edge is its own shortest path and all edges read one constant.
    """
    n, alpha = 12, 0.5
    g = nx.complete_graph(n)
    rng = np.random.default_rng(0)
    for u, v in g.edges():
        g[u][v]["weight"] = float(rng.uniform(low, high))
    lengths = nx.Graph()
    lengths.add_weighted_edges_from((u, v, 1 / d["weight"]) for u, v, d in g.edges(data=True))
    shortest = dict(nx.all_pairs_dijkstra_path_length(lengths))
    factor = abs(alpha - (1 - alpha) / (n - 1))
    orc = compute_orc(g, alpha=alpha, method="OTD")
    for u, v in g.edges():
        expected = 1 - factor * shortest[u][v] / lengths[u][v]["weight"]
        assert orc[u][v]["ricciCurvature"] == pytest.approx(expected, abs=1e-9)
    if high <= 2 * low:
        np.testing.assert_allclose(extract_curvatures(orc, "ricciCurvature"), 1 - factor, rtol=0, atol=1e-9)


def test_orc_is_zero_on_a_long_cycle():
    """C10 with alpha = 0.5: the two walk measures are translates of each other, so kappa = 0."""
    orc = compute_orc(nx.cycle_graph(10), method="OTD")
    np.testing.assert_allclose(extract_curvatures(orc, "ricciCurvature"), 0.0, rtol=0, atol=1e-9)


def test_orc_divides_by_the_length_of_the_edge_itself():
    """
    With alpha = 1 both measures are point masses, so the transport cost is the shortest-path
    distance. Edge (1, 2) has length 5 and a detour of length 4.5: its curvature is 1 - 4.5 / 5,
    and 0 on the edges that are their own shortest path.
    """
    g = nx.Graph()
    g.add_weighted_edges_from([(0, 1, 0.5), (1, 2, 0.2), (0, 2, 0.4), (2, 3, 0.3)])
    orc = compute_orc(g, alpha=1.0, method="OTD")
    expected = {(0, 1): 0.0, (1, 2): 0.1, (0, 2): 0.0, (2, 3): 0.0}
    for (u, v), value in expected.items():
        assert orc[u][v]["ricciCurvature"] == pytest.approx(value, abs=1e-9)


def test_orc_edge_without_weight_counts_as_weight_one():
    """A missing weight attribute is weight 1 under the two length maps (2.3.0)."""
    g = _weighted_ws(n=12, k=4)
    u, v = next(iter(g.edges()))
    del g[u][v]["weight"]
    explicit = g.copy()
    explicit[u][v]["weight"] = 1.0
    assert _orc_distance_graph(g, "inverse")[u][v]["weight"] == 1.0
    assert _orc_distance_graph(g, "neglog")[u][v]["weight"] == pytest.approx(1e-6)
    for metric in ("inverse", "neglog"):
        a = extract_curvatures(compute_orc(g, method="OTD", metric=metric), "ricciCurvature")
        b = extract_curvatures(compute_orc(explicit, method="OTD", metric=metric), "ricciCurvature")
        np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("w", [1e-9, 0.0, -0.2])
def test_neglog_clips_small_and_non_positive_weights(w):
    """The documented clip range [1e-6, 1] of metric='neglog'."""
    g = nx.Graph()
    g.add_edge(0, 1, weight=w)
    assert _orc_distance_graph(g, "neglog")[0][1]["weight"] == pytest.approx(-math.log(1e-6), rel=1e-12)


def test_orc_drops_a_self_loop_before_the_weight_check():
    """A zero-weight self-loop must not reach the positive-weight check of metric='inverse'."""
    g = _weighted_ws(n=12, k=4)
    looped = g.copy()
    looped.add_edge(0, 0, weight=0.0)
    a = compute_orc(g, method="OTD")
    b = compute_orc(looped, method="OTD")
    for u, v in g.edges():
        assert b[u][v]["ricciCurvature"] == pytest.approx(a[u][v]["ricciCurvature"], abs=1e-12)
    assert nx.number_of_selfloops(b) == 0


@pytest.mark.parametrize("metric", ["inverse", "neglog", "raw"])
def test_get_orc_is_compute_orc(metric):
    """The second public Ollivier-Ricci wrapper gives the same curvature, self-loops included."""
    g = _weighted_ws(n=12, k=4)
    g.add_edge(0, 0, weight=1.0)
    a = compute_orc(g, alpha=0.3, exp_power=2, method="OTD", metric=metric)
    b = get_orc(g, alpha_val=0.3, power_val=2, method_val="OTD", metric=metric)
    np.testing.assert_allclose(
        extract_curvatures(b, "ricciCurvature"), extract_curvatures(a, "ricciCurvature"), atol=1e-12
    )
    vec_a = compute_orc_vec([g, g], alpha=0.3, exp_power=2, method="OTD", metric=metric)
    vec_b = get_orc_vec([g, g], alpha_val=0.3, power_val=2, method_val="OTD", metric=metric)
    for x, y in zip(vec_a, vec_b, strict=True):
        np.testing.assert_allclose(
            extract_curvatures(y, "ricciCurvature"), extract_curvatures(x, "ricciCurvature"), atol=1e-12
        )


# --- entropy estimators -----------------------------------------------------------------------------

_H_NORMAL = {
    "shannon": 0.5 * math.log(2 * math.pi * math.e),
    "renyi": math.log(2 * math.sqrt(math.pi)),
    "tsallis": 1 - 1 / (2 * math.sqrt(math.pi)),
}


def _kind(name):
    return "renyi" if "renyi" in name else "tsallis" if "tsallis" in name else "shannon"


@pytest.mark.parametrize("name", [n for n in CURVATURE_ESTIMATORS if n != "histogram"])
def test_estimator_recovers_the_entropy_of_a_gaussian_and_a_uniform(name):
    """4000 samples: within 0.1 nat of the analytic Shannon, Renyi-2 or Tsallis-2 value."""
    rng = np.random.default_rng(0)
    gaussian = float(ESTIMATORS[name](_graph_with_curvatures(rng.standard_normal(4000))))
    uniform = float(ESTIMATORS[name](_graph_with_curvatures(rng.uniform(0, 1, 4000))))
    assert gaussian == pytest.approx(_H_NORMAL[_kind(name)], abs=0.1)
    assert uniform == pytest.approx(0.0, abs=0.1)


@pytest.mark.parametrize("name", ["vasicek", "van_es", "ebrahimi", "correa", "kde_plugin", "kozachenko", "histogram"])
def test_dithered_integers_recover_the_discrete_shannon_entropy(name):
    """With the tie-breaking jitter three equally frequent integers read as ln 3."""
    values = np.random.default_rng(0).permutation(np.repeat([0.0, 1.0, 2.0], 2000))
    assert float(ESTIMATORS[name](_graph_with_curvatures(values))) == pytest.approx(math.log(3), abs=0.03)


@pytest.mark.parametrize("name", ["kozachenko", "vasicek", "van_es", "ebrahimi", "correa"])
def test_differential_entropy_scale_property(name):
    """H(aX) = H(X) + ln a, in nats."""
    x = np.random.default_rng(1).standard_normal(2000)
    h1 = float(ESTIMATORS[name](_graph_with_curvatures(x)))
    h3 = float(ESTIMATORS[name](_graph_with_curvatures(3.0 * x)))
    assert h3 - h1 == pytest.approx(math.log(3), abs=1e-3)


@pytest.mark.parametrize(
    ("name", "method"), [("vasicek", "vasicek"), ("van_es", "van es"), ("ebrahimi", "ebrahimi"), ("correa", "correa")]
)
def test_spacing_estimators_call_their_own_scipy_method(name, method):
    """Each spacing estimator is scipy's method of the same name on the dithered sample."""
    x = np.random.default_rng(2).standard_normal(300)
    expected = float(differential_entropy(_dither(x), method=method))
    assert float(ESTIMATORS[name](_graph_with_curvatures(x))) == pytest.approx(expected, abs=1e-12)


def test_knn_renyi_uses_the_requested_order():
    """Order 3 and order 2 give different values on the same sample."""
    g = _graph_with_curvatures(np.random.default_rng(3).standard_normal(2000))
    assert abs(float(entropy_renyi(g, order=3)) - float(entropy_renyi(g, order=2))) > 1e-2


def test_histogram_miller_madow_exact():
    """Counts 4, 2, 2 over three integers: H = 1.5 ln 2 plus the correction (3 - 1) / (2 * 8)."""
    g = _graph_with_curvatures([0.0] * 4 + [1.0] * 2 + [2.0] * 2)
    assert entropy_histogram(g) == pytest.approx(1.5 * math.log(2) + 0.125, abs=1e-12)


def test_dither_stays_within_half_the_smallest_gap():
    """The jitter is U(-gap/2, +gap/2), with gap the smallest spacing between distinct values."""
    unit = np.repeat([0.0, 1.0, 2.0], 200)
    moved = np.abs(_dither(unit) - unit)
    assert 0.45 < moved.max() <= 0.5
    quarter = np.repeat([0.0, 0.25, 1.0], 200)
    assert np.abs(_dither(quarter) - quarter).max() <= 0.125


def test_default_estimator_is_kozachenko():
    """compute_entropy and vec_entropy use the registry default, the Kozachenko-Leonenko estimator."""
    g = _graph_with_curvatures(np.random.default_rng(5).standard_normal(200))
    assert DEFAULT_ENTROPY_METHOD == "kozachenko"
    assert compute_entropy([g])[0] == entropy_kozachenko(g)
    assert vec_entropy([g])[0] == entropy_kozachenko(g)


def test_von_neumann_uses_edge_weights():
    """Weighted path 0-1-2 with weights 1 and 3: Laplacian eigenvalues 0 and 4 -+ sqrt(7)."""
    g = nx.path_graph(3)
    g[0][1]["weight"], g[1][2]["weight"] = 1.0, 3.0
    p = np.array([4 - math.sqrt(7), 4 + math.sqrt(7)]) / 8
    assert entropy_von_neumann(g) == pytest.approx(float(-(p * np.log(p)).sum()), abs=1e-12)
    q = np.array([1.0, 3.0]) / 4  # unweighted path: eigenvalues 0, 1, 3
    assert entropy_von_neumann(nx.path_graph(3)) == pytest.approx(float(-(q * np.log(q)).sum()), abs=1e-12)


@pytest.mark.parametrize("name", CURVATURE_ESTIMATORS)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_curvature_reads_zero_with_a_warning(name, bad):
    """A NaN or infinite curvature value gives the contentless value 0.0, and says so."""
    values = [*np.random.default_rng(4).standard_normal(30), bad]
    with pytest.warns(RuntimeWarning, match="NaN or infinite") as caught:
        assert ESTIMATORS[name](_graph_with_curvatures(values)) == _CONTENTLESS_ENTROPY
    (warning,) = [w for w in caught if "NaN or infinite" in str(w.message)]
    assert warning.filename == __file__  # it names the line that asked for the entropy


def test_get_quantiles_values_and_order():
    """Quantiles 0.25, 0.5, 0.75 of 0..100 are 25, 50, 75, in that order."""
    g = _graph_with_curvatures(np.arange(101.0))
    np.testing.assert_allclose(get_quantiles(g, qs=[0.25, 0.5, 0.75]), [25.0, 50.0, 75.0])


# --- pipeline ---------------------------------------------------------------------------------------

_DEMO_ENTROPY = [-0.155671, -0.588677, -0.588677, -0.588677, -0.142568, 2.198625, 2.521763, 2.705591]


def test_run_pipeline_trace_of_the_seeded_demo():
    """
    The default read-out (1d Forman, Kozachenko-Leonenko) on the seeded demo series. A change of the
    estimator, its unit or its tie-breaking moves this trace.
    """
    conn = demo_connectivity(n_nodes=20, n_windows=8, seed=0)
    trace = run_pipeline(conn)["entropy"]
    np.testing.assert_allclose(trace, _DEMO_ENTROPY, atol=5e-7)
    assert not np.allclose(run_pipeline(conn, curvature_method="augmented")["entropy"], trace)
    np.testing.assert_allclose(run_pipeline(7.5 * conn)["entropy"], trace, rtol=0, atol=1e-12)


# --- statistics -------------------------------------------------------------------------------------


def test_two_sided_p_value_counts_absolute_values():
    """|null| >= |observed| holds once in four: (1 + 1) / 5. A right-tail count would give 4 / 5."""
    null = np.array([-3.0, -2.0, 1.0, 2.0])
    assert _permutation_p_value(null, observed=-2.5, n_perms=4, tail="two-sided") == pytest.approx(0.4)


def test_cohens_d_known_answers():
    """Pooled: (3.5 - 1.5) / sqrt(5/3). Paired: differences 1, 2, 3 have mean 2 and sd 1."""
    assert cohens_d([2, 3, 4, 5], [0, 1, 2, 3]) == pytest.approx(2 / math.sqrt(5 / 3))
    assert cohens_d([2, 4, 7], [1, 2, 4], paired=True) == pytest.approx(2.0)


# --- phase-locking value ----------------------------------------------------------------------------


def test_plv_known_values():
    """Phase difference alternating 0 and pi/2 gives sqrt(2)/2; 0 and pi gives 0; a fixed lag gives 1."""
    t = np.arange(400)
    phi = np.random.default_rng(1).uniform(0, 2 * np.pi, 400)
    quarter = np.where(t % 2 == 0, 0.0, np.pi / 2)
    assert compute_plv_pair(phi, phi + quarter) == pytest.approx(math.sqrt(2) / 2, abs=1e-12)
    assert compute_plv_matrix(np.vstack([phi, phi + quarter]))[0, 1] == pytest.approx(math.sqrt(2) / 2, abs=1e-12)
    assert compute_plv_pair(phi, phi + np.where(t % 2 == 0, 0.0, np.pi)) == pytest.approx(0.0, abs=1e-12)
    assert compute_plv_matrix(np.vstack([phi, phi + 1.3]))[0, 1] == pytest.approx(1.0, abs=1e-12)


def test_sliding_window_plv_windows_are_the_plv_of_their_own_samples():
    """Window k holds the PLV of samples [k * stride, k * stride + win)."""
    rng = np.random.default_rng(0)
    phases = rng.uniform(0, 2 * np.pi, (4, 300))
    phases[1, :150] = phases[0, :150] + 0.3  # channels 0 and 1 locked in the first half only
    graphs = sliding_window_plv(phases, 100, 50)
    assert len(graphs) == 5
    for k, g in enumerate(graphs):
        expected = compute_plv_matrix(phases[:, 50 * k : 50 * k + 100])
        np.fill_diagonal(expected, 0.0)
        np.testing.assert_allclose(nx.to_numpy_array(g, nodelist=range(4)), expected, atol=1e-12)
    assert graphs[0][0][1]["weight"] == pytest.approx(1.0, abs=1e-12)
    assert graphs[-1][0][1]["weight"] < 0.3


# --- invariance under node relabelling --------------------------------------------------------------


@pytest.mark.parametrize("which", ["frc", "afrc", "orc"])
def test_curvature_is_equivariant_under_node_relabelling(which):
    """Renaming the nodes and reordering the edges moves each curvature value with its edge."""
    g = _weighted_ws()
    h, mapping = _relabelled(g, 1)
    fn, attr = {
        "frc": (lambda x: compute_frc(x, method="1d"), "formanCurvature"),
        "afrc": (compute_afrc, "formanCurvature"),
        "orc": (lambda x: compute_orc(x, method="OTD"), "ricciCurvature"),
    }[which]
    cg, ch = fn(g), fn(h)
    for u, v in g.edges():
        assert ch[mapping[u]][mapping[v]][attr] == pytest.approx(cg[u][v][attr], abs=1e-9)


_ORDER_DEPENDENT = pytest.mark.xfail(
    strict=True,
    reason=(
        "The tie-breaking jitter is drawn in edge order, so on tied (integer) curvature the entropy depends on "
        "how the nodes are labelled (limit (4) of the jitter in hyphi/modeling/entropies.py). "
        "Removing this changes entropy values on tied data."
    ),
)


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=() if n == "histogram" else _ORDER_DEPENDENT) for n in CURVATURE_ESTIMATORS]
)
def test_entropy_is_invariant_under_node_relabelling_on_a_binary_graph(name):
    """Same curvature multiset, other edge order: the entropy of the distribution should not move."""
    g = nx.watts_strogatz_graph(60, 6, 0.2, seed=1)
    h, _ = _relabelled(g, 0)
    a = float(ESTIMATORS[name](compute_frc(g, method="1d")))
    b = float(ESTIMATORS[name](compute_frc(h, method="1d")))
    assert b == pytest.approx(a, abs=1e-9)


def test_entropy_under_a_gain_on_a_large_complete_graph():
    """
    The curvature of a complete graph ignores a common gain up to rounding (about 1e-12). The
    jitter is seeded from the values rounded to 9 decimals, so with thousands of edges a value can
    fall on the other side of a rounding step and the jitter is drawn anew: the entropy then agrees
    to about 1e-4, not to the last digit.
    """
    g = nx.complete_graph(64)
    rng = np.random.default_rng(0)
    for u, v in g.edges():
        g[u][v]["weight"] = float(rng.uniform(0.05, 0.95))
    base = compute_afrc(g)
    for gain in (0.05, 3.7, 40.0):
        scaled = g.copy()
        for u, v in scaled.edges():
            scaled[u][v]["weight"] *= gain
        curved = compute_afrc(scaled)
        np.testing.assert_allclose(extract_curvatures(curved), extract_curvatures(base), rtol=0, atol=1e-9)
        for name in ("kozachenko", "renyi"):
            assert float(ESTIMATORS[name](curved)) == pytest.approx(float(ESTIMATORS[name](base)), abs=1e-3)


# --- release metadata -------------------------------------------------------------------------------


def test_version_is_the_same_in_the_three_files_a_release_touches():
    """pyproject.toml, CITATION.cff and the citation line of the README name one version."""
    version = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    cff = re.search(r'^version:\s*"?([^"\n]+)"?\s*$', (_REPO / "CITATION.cff").read_text(encoding="utf-8"), re.M)
    assert cff is not None
    assert cff.group(1) == version
    assert f"(v{version})" in (_REPO / "README.md").read_text(encoding="utf-8")
