"""Gain invariance of the curvature read-outs (docs/gain-invariance.md) and the binary-graph cases.

A uniform gain multiplies every edge weight by the same ``c > 0``. The defaults (1d Forman,
augmented Forman with area faces, Ollivier-Ricci with ``1 / w`` lengths and uniform walk masses)
must not change; neglog Ollivier-Ricci and unit-face augmented Forman must change, as documented. On
binary graphs every option must agree with the unweighted value. The expected values come from the
reference implementations of ``tests/reference``.
"""

import networkx as nx
import numpy as np
import pytest
from hyphi import backends
from hyphi.analyses import prune_graph_by_weight
from hyphi.benchmarks import curvature_entropy_matrix
from hyphi.modeling.curvatures import compute_forman_curvature
from hyphi.modeling.entropies import ESTIMATORS, _dither
from hyphi.modeling.graph_curvatures import compute_afrc, compute_frc, compute_orc, extract_curvatures
from hyphi.simulation.interbrain_noise import (
    augmented_forman,
    bipartite_threshold,
    population_correlation,
    proportional_threshold,
)

from .reference import forman, ollivier

GAINS = [0.05, 0.5, 3.0, 40.0]
# Every registered estimator that scores a curvature distribution ("kde" is an alias of "kde_plugin").
CURVATURE_ESTIMATORS = tuple(name for name in ESTIMATORS if name not in {"kde", "von_neumann"})
TOL = 1e-10
INVARIANT_TOL = 1e-9  # curvatures equal to rounding under a gain
CHANGED = 1e-2  # a read-out that depends on the gain moves by more than this
ENTROPY_TOL = 1e-12
MIN_CURVATURE = 0.1  # the 2.2.0 neglog bug set every binary-graph curvature to 0


def _weighted(n=24, k=6, p=0.3, seed=0, lo=0.05, hi=0.95):
    g = nx.watts_strogatz_graph(n, k, p, seed=seed)
    rng = np.random.default_rng(seed)
    for u, v in g.edges():
        g[u][v]["weight"] = float(rng.uniform(lo, hi))
    return g


def _scaled(g, c):
    h = g.copy()
    for u, v in h.edges():
        h[u][v]["weight"] *= c
    return h


def _binary_karate():
    g = nx.karate_club_graph()
    for u, v in g.edges():
        g[u][v]["weight"] = 1.0
    return g


def _orc(g, **kw):
    return extract_curvatures(compute_orc(g, method="OTD", **kw), "ricciCurvature")


def _afrc(g, **kw):
    return extract_curvatures(compute_afrc(g, **kw))


def _frc(g):
    return extract_curvatures(compute_frc(g, method="1d"))


def _on_edges(g, matrix):
    """Values of a reference matrix in the edge order of g (nodes 0 to n - 1)."""
    return np.array([matrix[u, v] for u, v in g.edges()])


# --- binary graphs -------------------------------------------------------------


@pytest.mark.parametrize("metric", ["inverse", "neglog", "raw"])
def test_orc_binary_graph_matches_unweighted_reference(metric):
    """All weights 1: every metric gives the unweighted Ollivier-Ricci curvature, not 0 (the 2.2.0 neglog bug)."""
    g = _binary_karate()
    expected = _on_edges(g, ollivier.ollivier_ricci(ollivier.edge_lengths(nx.to_numpy_array(g), "raw")))
    got = _orc(g, metric=metric)
    assert np.abs(got).max() > MIN_CURVATURE
    assert np.allclose(got, expected, rtol=0, atol=INVARIANT_TOL)


@pytest.mark.parametrize("face_weight", ["area", "unit"])
def test_afrc_binary_graph_matches_reference(face_weight):
    """Area and unit faces coincide on binary graphs and equal 4 - deg(u) - deg(v) + 3 * (triangles on the edge)."""
    g = _binary_karate()
    a = nx.to_numpy_array(g)
    expected = _on_edges(g, forman.forman_augmented_unweighted(a))
    assert np.array_equal(_afrc(g, face_weight=face_weight), expected)
    assert np.allclose(
        backends.forman_curvature(g, "augmented", backend="numpy", face_weight=face_weight),
        expected,
        rtol=0,
        atol=TOL,
    )
    assert np.allclose(np.sort(augmented_forman(a, face_weight)[2]), np.sort(expected), rtol=0, atol=TOL)


def test_frc_1d_unchanged_against_reference():
    """1d Forman is the reference value on a weighted graph (no face weight enters)."""
    g = _weighted()
    assert np.allclose(_frc(g), _on_edges(g, forman.forman_ricci(nx.to_numpy_array(g))), rtol=0, atol=TOL)


def test_unit_faces_reproduce_the_reference_on_weighted_graphs():
    """face_weight='unit' is the augmented FRC of Samal et al. (2018) with unit faces (the 2.2.0 value)."""
    g = _weighted()
    expected = _on_edges(g, forman.forman_ricci(nx.to_numpy_array(g), "unit"))
    assert np.allclose(_afrc(g, face_weight="unit"), expected, rtol=0, atol=TOL)


def test_area_faces_node_curvature_is_the_mean_of_incident_edges():
    """Node values follow the reference rule: the mean over incident edges."""
    h = compute_afrc(_weighted())
    for n in h.nodes():
        vals = [h[n][m]["formanCurvature"] for m in h[n]]
        assert h.nodes[n]["formanCurvature"] == pytest.approx(np.mean(vals))


def test_compute_forman_curvature_uses_the_face_weight():
    """The embedding helper takes the same face weight as compute_frc."""
    rng = np.random.default_rng(3)
    x = rng.uniform(size=(15, 2))
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    cut = 0.5
    unit, g = compute_forman_curvature(d, threshold=cut, face_weight="unit")
    assert np.allclose(unit, _on_edges(g, forman.forman_ricci(np.where(d > cut, 0, d), "unit")), rtol=0, atol=TOL)
    area, _ = compute_forman_curvature(d, threshold=cut)
    assert np.allclose(area, extract_curvatures(compute_afrc(g)), rtol=0, atol=TOL)


# --- invariant under a uniform gain ---------------------------------------------


@pytest.mark.parametrize("c", GAINS)
def test_orc_inverse_is_gain_invariant(c):
    """1 / w lengths with uniform masses (exp_power=0): invariant, exact transport."""
    g = _weighted()
    assert np.allclose(_orc(_scaled(g, c)), _orc(g), rtol=0, atol=INVARIANT_TOL)


@pytest.mark.parametrize("c", GAINS)
def test_orc_inverse_is_gain_invariant_with_default_method(c):
    """The same with the default transport method (exact solver on small neighbourhoods)."""
    g = _weighted(n=16, k=4)
    k0 = extract_curvatures(compute_orc(g), "ricciCurvature")
    kc = extract_curvatures(compute_orc(_scaled(g, c)), "ricciCurvature")
    assert np.allclose(kc, k0, rtol=0, atol=INVARIANT_TOL)


@pytest.mark.parametrize("c", GAINS)
def test_orc_inverse_is_gain_invariant_with_base_one(c):
    """base=1 also gives uniform masses, whatever exp_power."""
    g = _weighted()
    assert np.allclose(
        _orc(_scaled(g, c), base=1.0, exp_power=2.0), _orc(g, base=1.0, exp_power=2.0), rtol=0, atol=INVARIANT_TOL
    )


@pytest.mark.parametrize("c", GAINS)
def test_afrc_area_is_gain_invariant(c):
    """Area faces: invariant, through every entry point."""
    g = _weighted()
    assert np.allclose(_afrc(_scaled(g, c)), _afrc(g), rtol=0, atol=INVARIANT_TOL)
    for backend in ("numpy", "networkx"):  # networkx falls back to the numpy kernel for area faces
        k0 = backends.forman_curvature(g, "augmented", backend=backend)
        kc = backends.forman_curvature(_scaled(g, c), "augmented", backend=backend)
        assert np.allclose(kc, k0, rtol=0, atol=INVARIANT_TOL)


@pytest.mark.parametrize("c", GAINS)
def test_frc_1d_is_gain_invariant(c):
    """1d Forman with unit node weights: invariant."""
    g = _weighted()
    assert np.allclose(_frc(_scaled(g, c)), _frc(g), rtol=0, atol=INVARIANT_TOL)
    k0 = backends.forman_curvature(g, "1d", backend="numpy")
    assert np.allclose(backends.forman_curvature(_scaled(g, c), "1d", backend="numpy"), k0, rtol=0, atol=INVARIANT_TOL)


@pytest.mark.parametrize("c", GAINS)
def test_curvature_entropy_is_gain_invariant(c):
    """The entropies follow the invariant curvatures.

    The curvatures agree to rounding (tests above), and the tie-breaking jitter is seeded from the
    rounded values, so the entropies agree to rounding too.
    """
    series = [_weighted(n=16, k=4, p=p, seed=i) for i, p in enumerate((0.0, 0.2, 0.6))]
    kw = {"curvatures": ("frc", "afrc", "orc"), "estimators": CURVATURE_ESTIMATORS}
    m0 = curvature_entropy_matrix(series, **kw)
    mc = curvature_entropy_matrix([_scaled(g, c) for g in series], **kw)
    cols = ["mean_entropy", "std_entropy", "entropy_range"]
    assert np.allclose(mc[cols].to_numpy(), m0[cols].to_numpy(), rtol=0, atol=ENTROPY_TOL, equal_nan=True)


def test_dither_ignores_last_digit_differences():
    """The jitter seed and gap come from rounded values, with -0.0 and 0.0 alike."""
    rng = np.random.default_rng(0)
    k = np.concatenate([rng.normal(size=50), [0.0, 0.0, 3.0]])
    k_noisy = k * (1 + 1e-14)
    k_noisy[-3] = -0.0
    assert np.array_equal(_dither(k_noisy), _dither(k))


# --- not invariant (documented) ---------------------------------------------------


def test_orc_neglog_is_not_gain_invariant():
    """-log lengths shift by -log(c) and the curvature changes."""
    g = _weighted()
    assert np.abs(_orc(_scaled(g, 0.5), metric="neglog") - _orc(g, metric="neglog")).max() > CHANGED


def test_orc_inverse_with_length_dependent_masses_is_not_gain_invariant():
    """exp_power != 0 with base != 1 makes the masses depend on the lengths."""
    g = _weighted()
    k0, kc = _orc(g, exp_power=2.0), _orc(_scaled(g, 0.5), exp_power=2.0)
    assert np.abs(kc - k0).max() > CHANGED / 10


def test_afrc_unit_is_not_gain_invariant():
    """Unit faces: the face term grows as c^2."""
    g = _weighted()
    assert np.abs(_afrc(_scaled(g, 3.0), face_weight="unit") - _afrc(g, face_weight="unit")).max() > CHANGED


# --- thresholds ---------------------------------------------------------------------


@pytest.mark.parametrize("c", [0.25, 0.7, 2.0])
def test_proportional_thresholds_commute_with_a_gain(c):
    """Keeping a fixed share of the strongest edges commutes with a gain."""
    corr = population_correlation(0.3)
    assert np.allclose(proportional_threshold(c * corr, 0.2), c * proportional_threshold(corr, 0.2), atol=1e-15)
    assert np.allclose(bipartite_threshold(c * corr, 40, 0.2), c * bipartite_threshold(corr, 40, 0.2), atol=1e-15)


def test_absolute_threshold_does_not_commute_with_a_gain():
    """A fixed cut-off keeps different edges once the weights are scaled."""
    g = _weighted()
    c, cut = 0.5, 0.4
    pruned_then_scaled = _scaled(prune_graph_by_weight(g, cut), c)
    scaled_then_pruned = prune_graph_by_weight(_scaled(g, c), cut)
    assert set(pruned_then_scaled.edges()) != set(scaled_then_pruned.edges())
