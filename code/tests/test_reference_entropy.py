"""
Entropy estimators of the package against independent reference implementations.

The reference (``tests/reference/entropy.py``) evaluates each published estimator with explicit
loops. The estimators of the package first break ties with a seeded jitter (``_dither``), so each
comparison hands the same jittered sample to the reference. The jitter has a test of its own.

The spacing and nearest-neighbour estimators agree to about 1e-15, and ``TOL = 1e-12`` leaves room
for another summation order or mathematical library. KDEpy truncates its kernel, so the kernel
estimators are compared within a bracket
(``test_kernel_estimators_lie_between_the_exact_and_the_truncated_sum``).
"""

import math

import networkx as nx
import numpy as np
import pytest
from hyphi.analyses import compute_entropy
from hyphi.modeling import entropies
from KDEpy.bw_selection import improved_sheather_jones
from scipy.special import digamma

from .reference import entropy as ref
from .reference import forman
from .reference.cases import Tally, random_weights, to_networkx

TOL = 1e-12
CURVATURE = "formanCurvature"
# KDEpy evaluates the Gaussian kernel with a tree and leaves out kernel values below its ``eps`` of
# 1e-3; the tree search has a tolerance of its own, so twice that value bounds what can be left out.
KERNEL_CUT = 2e-3
KERNEL_SLACK = 1e-7  # the package adds 1e-10 to the density before it takes the logarithm
KERNEL_TOL = 1e-3  # width of the truncation bracket for samples with a spread of order 1
# The jitter is drawn anew when the values change, which moves the closest pairs of a sample; the
# nearest-neighbour estimators then move by up to about 1e-3 nats at n = 200.
JITTER_TOL = 2e-3
# Bias of the estimators on 400 jittered integers, where they recover the discrete entropy (about 0.05).
DISCRETE_TOL = 0.1
SEEDED_GRAPHS = 6
DISTINCT = 1e-3  # two definitions that differ give values further apart than this


def _samples():
    """Six samples chosen for their ties and sizes, and the edge curvatures of sixteen seeded graphs."""
    rng = np.random.default_rng(0)
    samples = {
        "normal": rng.normal(size=60),
        "uniform": rng.uniform(-3, 5, size=97),
        "integers": rng.integers(-6, 3, size=120).astype(float),
        "rounded": np.round(rng.normal(size=45), 1),
        "five": np.array([0.3, -1.2, 2.5, 0.31, 7.0]),
        "constant": np.full(30, 2.0),
    }
    # Curvature from the reference: continuous on weighted graphs, integers with many ties on unweighted ones.
    for seed in range(4):
        for weighted in (True, False):
            weights = random_weights(12 + seed, 0.4, seed, weighted=weighted)
            for face_weight in (None, "area"):
                curvature = forman.forman_ricci(weights, face_weight)[np.triu(weights, 1) > 0]
                samples[f"forman-{seed}-{'weighted' if weighted else 'binary'}-{face_weight}"] = curvature
    return samples


SAMPLES = _samples()
NORMAL_200 = np.random.default_rng(1).normal(size=200)


def _graph(values):
    """Path graph whose edges carry the given values as their curvature."""
    graph = nx.path_graph(len(values) + 1)
    for (u, v), value in zip(graph.edges(), values, strict=True):
        graph[u][v][CURVATURE] = float(value)
    return graph


def _window(n):
    """Default window of ``scipy.stats.differential_entropy``, as its documentation states it."""
    return math.floor(math.sqrt(n) + 0.5)


# (estimator of the package, reference on the jittered sample, name of the reference function)
ESTIMATORS = [
    pytest.param(entropies.entropy_vasicek, lambda x: ref.vasicek(x, _window(x.size)), "vasicek", id="vasicek"),
    pytest.param(
        lambda g: entropies.entropy_vasicek(g, window_length=2),
        lambda x: ref.vasicek(x, 2),
        "vasicek",
        id="vasicek-window2",
    ),
    pytest.param(entropies.entropy_van_es, lambda x: ref.van_es(x, _window(x.size)), "van_es", id="van_es"),
    pytest.param(entropies.entropy_ebrahimi, lambda x: ref.ebrahimi(x, _window(x.size)), "ebrahimi", id="ebrahimi"),
    pytest.param(entropies.entropy_correa, lambda x: ref.correa(x, _window(x.size)), "correa", id="correa"),
    pytest.param(entropies.entropy_kozachenko, ref.kozachenko_leonenko, "kozachenko_leonenko", id="kozachenko"),
    pytest.param(
        lambda g: entropies.entropy_kozachenko(g, k=2),
        lambda x: ref.kozachenko_leonenko(x, 2),
        "kozachenko_leonenko",
        id="kozachenko-k2",
    ),
    pytest.param(entropies.entropy_renyi, ref.knn_renyi, "knn_renyi", id="renyi"),
    pytest.param(
        lambda g: entropies.entropy_renyi(g, order=1.5, k=3),
        lambda x: ref.knn_renyi(x, 1.5, 3),
        "knn_renyi",
        id="renyi-1.5-k3",
    ),
    pytest.param(
        lambda g: entropies.entropy_renyi(g, order=1), lambda x: ref.knn_renyi(x, 1), "knn_shannon_limit", id="renyi-1"
    ),
    pytest.param(entropies.entropy_tsallis, ref.knn_tsallis, "knn_tsallis", id="tsallis"),
    pytest.param(
        lambda g: entropies.entropy_tsallis(g, order=3), lambda x: ref.knn_tsallis(x, 3), "knn_tsallis", id="tsallis-3"
    ),
    pytest.param(
        lambda g: entropies.entropy_tsallis(g, order=1),
        lambda x: ref.knn_tsallis(x, 1),
        "knn_shannon_limit",
        id="tsallis-1",
    ),
]


# --- the reference against closed forms -------------------------------------------------------------


@pytest.mark.parametrize("n", [5, 12, 40])
def test_reference_closed_forms_on_equally_spaced_points(n):
    """On the points 0, 1, ..., n - 1 every estimator can be written down by hand."""
    grid = np.arange(n, dtype=float)
    harmonic = sum(1 / k for k in range(1, n + 1))
    assert ref.vasicek(grid, 1) == pytest.approx(math.log(n) - 2 * math.log(2) / n, abs=TOL)
    assert ref.van_es(grid, 1) == pytest.approx(harmonic, abs=TOL)
    assert ref.ebrahimi(grid, 1) == pytest.approx(math.log(n), abs=TOL)
    assert ref.correa(grid, 1) == pytest.approx(math.log(n) - 2 * math.log(1.5) / n, abs=TOL)
    # Second neighbour: at distance 1 inside the grid and 2 at its two ends.
    psi_n, psi_2 = digamma(n), digamma(2)
    ends = 2 * math.log(2) / n
    assert ref.digamma_integer(n) == pytest.approx(psi_n, abs=TOL)
    assert ref.kozachenko_leonenko(grid, 2) == pytest.approx(psi_n - psi_2 + math.log(2) + ends, abs=TOL)
    assert ref.knn_shannon_limit(grid, 2) == pytest.approx(math.log(n - 1) - psi_2 + math.log(2) + ends, abs=TOL)
    assert ref.knn_power_integral(grid, 2, 2) == pytest.approx(1 / (2 * n), abs=TOL)
    assert ref.knn_renyi(grid, 2, 2) == pytest.approx(math.log(2 * n), abs=TOL)
    assert ref.knn_tsallis(grid, 2, 2) == pytest.approx(1 - 1 / (2 * n), abs=TOL)


def test_reference_closed_forms_for_counts_kernels_graphs_and_series():
    """Small cases with a value known by hand, one per remaining reference function."""
    assert ref.discrete_shannon([5, 5, 5, 5]) == pytest.approx(math.log(4), abs=TOL)
    assert ref.miller_madow([4, 2, 2]) == pytest.approx(1.5 * math.log(2) + 0.125, abs=TOL)
    assert ref.miller_madow([7, 0, 0]) == 0.0

    peak = 1 / (0.5 * math.sqrt(2 * math.pi))
    pair = ref.gaussian_kde_at_sample(np.array([0.0, 1.0]), 0.5)
    assert pair == pytest.approx([peak * (1 + math.exp(-2)) / 2] * 2, abs=TOL)
    assert ref.gaussian_kde_at_sample(np.array([0.0, 1.0]), 0.5, drop_below=peak / 2) == pytest.approx([peak / 2] * 2)
    assert ref.resubstitution_shannon(pair) == pytest.approx(-math.log(pair[0]), abs=TOL)
    assert ref.resubstitution_renyi(pair, 2) == pytest.approx(-math.log(pair[0]), abs=TOL)
    assert ref.resubstitution_tsallis(pair, 2) == pytest.approx(1 - pair[0], abs=TOL)

    complete = np.ones((6, 6)) - np.eye(6)
    assert ref.von_neumann(complete) == pytest.approx(math.log(5), abs=TOL)
    path = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 3.0], [0.0, 3.0, 0.0]])  # Laplacian eigenvalues 0 and 4 -+ sqrt(7)
    shares = np.array([4 - math.sqrt(7), 4 + math.sqrt(7)]) / 8
    assert ref.von_neumann(path) == pytest.approx(-float(np.sum(shares * np.log(shares))), abs=TOL)

    assert ref.permutation_entropy(np.arange(30.0), 3) == 0.0
    assert ref.permutation_entropy(np.tile([0.0, 1.0], 10)[:-1], 2) == pytest.approx(math.log(2), abs=TOL)
    assert ref.sample_entropy(np.tile([0.0, 1.0], 10)) == pytest.approx(0.0, abs=TOL)


@pytest.mark.parametrize("scale", [0.01, 1000.0])
def test_reference_estimators_follow_the_scale_laws_exactly(scale):
    """``H(c X) = H(X) + log c`` for Shannon and Renyi entropy, ``1 - T_2(c X) = (1 - T_2(X)) / c`` for Tsallis."""
    x = NORMAL_200[:80]
    m = _window(x.size)
    shift = math.log(scale)
    for estimator in (ref.vasicek, ref.van_es, ref.ebrahimi, ref.correa):
        assert estimator(scale * x, m) == pytest.approx(estimator(x, m) + shift, abs=TOL)
    assert ref.kozachenko_leonenko(scale * x) == pytest.approx(ref.kozachenko_leonenko(x) + shift, abs=TOL)
    assert ref.knn_renyi(scale * x) == pytest.approx(ref.knn_renyi(x) + shift, abs=TOL)
    assert (1 - ref.knn_tsallis(scale * x)) * scale == pytest.approx(1 - ref.knn_tsallis(x), abs=TOL)
    density, scaled = ref.gaussian_kde_at_sample(x, 0.3), ref.gaussian_kde_at_sample(scale * x, scale * 0.3)
    assert ref.resubstitution_shannon(scaled) == pytest.approx(ref.resubstitution_shannon(density) + shift, abs=TOL)
    assert ref.resubstitution_renyi(scaled) == pytest.approx(ref.resubstitution_renyi(density) + shift, abs=TOL)


# --- the package against the reference -------------------------------------------------------------


@pytest.mark.parametrize(("estimator", "reference", "name"), ESTIMATORS)
def test_estimator_matches_reference_on_the_jittered_sample(estimator, reference, name, record_property):
    """Spacing and nearest-neighbour estimators return the value of the published formula."""
    tally = Tally(name)
    for sample in SAMPLES.values():
        tally.scalar(estimator(_graph(sample)), reference(entropies._dither(sample)))
    assert tally.report(record_property) <= TOL


def test_default_estimator_is_kozachenko_leonenko(record_property):
    """``compute_entropy`` and ``vec_entropy`` without a method return the Kozachenko-Leonenko value."""
    graphs = [_graph(sample) for sample in SAMPLES.values()]
    expected = [ref.kozachenko_leonenko(entropies._dither(sample)) for sample in SAMPLES.values()]
    tally = Tally("kozachenko_leonenko")
    for got in (compute_entropy(graphs), entropies.vec_entropy(graphs)):
        for value, reference in zip(got, expected, strict=True):
            tally.scalar(value, reference)
    assert entropies.DEFAULT_ENTROPY_METHOD == "kozachenko"
    assert tally.report(record_property) <= TOL


def test_jitter_stays_within_half_the_smallest_gap_and_is_reproducible():
    """The documented contract of the tie-breaking jitter, on values rounded to 9 decimals."""
    for sample in SAMPLES.values():
        rounded = np.round(sample, 9)
        distinct = np.unique(rounded)
        gap = float(np.diff(distinct).min()) if distinct.size > 1 else 1.0
        jittered = entropies._dither(sample)
        assert np.abs(jittered - rounded).max() <= gap / 2
        assert np.unique(jittered).size == jittered.size
        assert np.array_equal(jittered, entropies._dither(sample))


@pytest.mark.parametrize("bandwidth", [0.3, 1.0, "ISJ"])
def test_kernel_estimators_lie_between_the_exact_and_the_truncated_sum(bandwidth, record_property):
    """The kernel estimators are the resubstitution estimates of a Gaussian kernel density.

    KDEpy leaves out kernel values below about 1e-3, so its density is never above the exact sum and
    never below the sum without the terms under ``KERNEL_CUT``. Every entropy here falls as the
    density rises, which puts the package value between the two reference values. With ``bw="ISJ"``
    the reference takes the bandwidth that KDEpy selects for the sample.
    """
    tally = Tally("gaussian_kde_at_sample")
    for name in ("normal", "uniform", "integers", "rounded", "constant"):
        jittered = entropies._dither(SAMPLES[name])
        h = float(improved_sheather_jones(jittered[:, None])) if bandwidth == "ISJ" else bandwidth
        exact = ref.gaussian_kde_at_sample(jittered, h)
        truncated = ref.gaussian_kde_at_sample(jittered, h, drop_below=KERNEL_CUT)
        graph = _graph(SAMPLES[name])
        for got, plug_in in (
            (entropies.entropy_kde_plugin(graph, bw=bandwidth), ref.resubstitution_shannon),
            (entropies.entropy_kde_renyi(graph, bw=bandwidth), ref.resubstitution_renyi),
            (entropies.entropy_kde_renyi(graph, order=0.5, bw=bandwidth), lambda f: ref.resubstitution_renyi(f, 0.5)),
            (entropies.entropy_kde_renyi(graph, order=1, bw=bandwidth), ref.resubstitution_shannon),
            (entropies.entropy_kde_tsallis(graph, bw=bandwidth), ref.resubstitution_tsallis),
            (entropies.entropy_kde_tsallis(graph, order=3, bw=bandwidth), lambda f: ref.resubstitution_tsallis(f, 3)),
            (entropies.entropy_kde_tsallis(graph, order=1, bw=bandwidth), ref.resubstitution_shannon),
        ):
            assert plug_in(exact) - KERNEL_SLACK <= got <= plug_in(truncated) + KERNEL_SLACK
            tally.scalar(got, plug_in(exact))
    assert tally.report(record_property) <= KERNEL_TOL


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_kernel_estimators_fall_back_to_a_rule_of_thumb_when_the_selector_fails(record_property):
    """Five points are too few for the bandwidth selector; the estimators then use Silverman's rule."""
    sample = SAMPLES["five"]
    jittered = entropies._dither(sample)
    with pytest.raises(ValueError, match="did not converge"):
        improved_sheather_jones(jittered[:, None])
    graph = _graph(sample)
    for estimator in (entropies.entropy_kde_plugin, entropies.entropy_kde_renyi, entropies.entropy_kde_tsallis):
        assert estimator(graph) == estimator(graph, bw="silverman")
    exact = ref.gaussian_kde_at_sample(jittered, 1.0)
    truncated = ref.gaussian_kde_at_sample(jittered, 1.0, drop_below=KERNEL_CUT)
    got = entropies.entropy_kde_plugin(graph, bw=1.0)
    lower, upper = ref.resubstitution_shannon(exact), ref.resubstitution_shannon(truncated)
    assert lower - KERNEL_SLACK <= got <= upper + KERNEL_SLACK
    tally = Tally("gaussian_kde_at_sample")
    tally.scalar(got, lower)
    assert tally.report(record_property) <= KERNEL_TOL


def test_histogram_entropy_on_integer_values_and_on_given_bins(record_property):
    """One cell per integer by default, equal-width cells for a bin count, Miller's correction on top."""
    tally = Tally("miller_madow")
    integers = SAMPLES["integers"]
    tally.scalar(
        entropies.entropy_histogram(_graph(integers)), ref.miller_madow(np.unique(integers, return_counts=True)[1])
    )
    sample = SAMPLES["uniform"]
    low, high = float(sample.min()), float(sample.max())
    for bins in (4, 9, 16):
        cells = np.minimum(((sample - low) / (high - low) * bins).astype(int), bins - 1)
        tally.scalar(
            entropies.entropy_histogram(_graph(sample), bins=bins),
            ref.miller_madow(np.bincount(cells, minlength=bins)),
        )
    # Values that are no integers go to numpy.histogram with its "auto" rule, as documented.
    for name in ("normal", "uniform", "rounded"):
        counts = np.histogram(SAMPLES[name], bins="auto")[0]
        tally.scalar(entropies.entropy_histogram(_graph(SAMPLES[name])), ref.miller_madow(counts))
    assert tally.report(record_property) <= TOL


def test_von_neumann_entropy_is_that_of_the_trace_normalised_laplacian(record_property):
    """The density matrix is ``L / tr(L)`` with ``L = D - A``, on weighted and unweighted graphs."""
    tally = Tally("von_neumann")
    for seed in range(SEEDED_GRAPHS):
        weights = random_weights(9, 0.4, seed, connected=seed % 2 == 0, weighted=seed < SEEDED_GRAPHS - 2)
        tally.scalar(entropies.entropy_von_neumann(to_networkx(weights)), ref.von_neumann(weights))
    assert tally.report(record_property) <= TOL


def test_von_neumann_entropy_is_not_that_of_the_symmetric_normalised_laplacian():
    """The density matrix ``L / tr(L)`` is not that of ``I - D^(-1/2) A D^(-1/2)``, which gives another value."""
    weights = random_weights(9, 0.4, seed=0)
    degree = weights.sum(axis=1)
    normalised = np.eye(9) - weights / np.sqrt(np.outer(degree, degree))
    shares = np.linalg.eigvalsh(normalised / np.trace(normalised))
    other = -float(np.sum(shares[shares > 0] * np.log(shares[shares > 0])))
    got = entropies.entropy_von_neumann(to_networkx(weights))
    assert got == pytest.approx(ref.von_neumann(weights), abs=TOL)
    assert abs(got - other) > DISTINCT


@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_permutation_entropy_matches_reference(order, record_property):
    """Ordinal patterns of consecutive values, with unit delay."""
    tally = Tally("permutation_entropy")
    for seed in range(5):
        series = np.random.default_rng(seed).normal(size=90).cumsum()
        tally.scalar(entropies.permutation_entropy(series, order=order), ref.permutation_entropy(series, order))
    assert tally.report(record_property) <= TOL


@pytest.mark.parametrize(("m", "r"), [(2, None), (1, 0.5), (3, 1.0)])
def test_sample_entropy_matches_reference_when_the_last_template_matches_nothing(m, r, record_property):
    """The package forms one more template of length ``m`` than the definition (see the expected failure below).

    A far outlier at the end of the series makes that extra template match no other, and the two
    counts are then the same: everything else in the algorithm agrees.
    """
    tally = Tally("sample_entropy")
    for seed in range(5):
        series = np.append(np.random.default_rng(seed).normal(size=60), 25.0)
        tally.scalar(entropies.sample_entropy(series, m=m, r=r), ref.sample_entropy(series, m, r))
    assert tally.report(record_property) <= TOL


# --- where the package and the definition differ ----------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="sample_entropy counts templates of length m over N - m + 1 starting points, "
    "Richman and Moorman (2000) use N - m for both lengths",
)
@pytest.mark.parametrize("series", [np.tile([0.0, 1.0], 10), NORMAL_200[:60]], ids=["periodic", "normal"])
def test_sample_entropy_uses_the_same_starting_points_for_both_template_lengths(series):
    """A strictly periodic series has sample entropy 0 by the definition; the package returns 0.118 for 20 points."""
    assert entropies.sample_entropy(series) == pytest.approx(ref.sample_entropy(series), abs=TOL)


@pytest.mark.xfail(
    strict=True,
    reason="entropy_histogram takes values that are close to integers in relative terms for integers, "
    "so 500 values within 0.02 of 3000 fall into one cell where numpy's rule gives ten",
)
def test_histogram_entropy_bins_large_non_integer_values_as_documented():
    """Non-integer values go to ``numpy.histogram`` with ``bins="auto"``, as the docstring says."""
    sample = 3000 + np.random.default_rng(0).uniform(-0.02, 0.02, size=500)
    expected = ref.miller_madow(np.histogram(sample, bins="auto")[0])
    assert entropies.entropy_histogram(_graph(sample)) == pytest.approx(expected, abs=TOL)


@pytest.mark.xfail(
    strict=True,
    reason="Values that differ in the sixteenth digit only are no integers, so they go to numpy.histogram "
    "with bins='auto', which cannot divide a range of 1e-16: NumPy 2 raises, NumPy 1.26 puts them into two cells",
)
def test_histogram_entropy_of_values_equal_up_to_rounding_is_zero():
    """Fifty values that agree to fifteen digits fill one cell, and one cell has entropy 0.

    Every other estimator of the module reads such values as ties, because the jitter works on
    values rounded to 9 decimals.
    """
    sample = np.array([0.5333333333333333, 0.5333333333333334] * 25)
    assert entropies.entropy_histogram(_graph(sample)) == pytest.approx(ref.miller_madow([sample.size]), abs=TOL)


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param([], id="ties-only"),
        pytest.param(
            [1.000001],
            id="one-close-value",
            marks=pytest.mark.xfail(
                strict=True,
                reason="The width of the jitter is the smallest gap between distinct values, so one value "
                "1e-6 away from another leaves 400 tied integers nearly tied and the estimate drops to about -12",
            ),
        ),
    ],
)
@pytest.mark.parametrize("name", ["kozachenko", "vasicek", "kde_plugin"])
def test_jittered_integers_recover_the_discrete_entropy(name, extra):
    """Unit-spaced ties with a jitter of half a unit read as the Shannon entropy of their frequencies.

    Four integers, 100 times each, have a discrete entropy of ``log 4``. One more value next to one
    of them changes the frequencies by 1 in 400 and the discrete entropy by 0.015 nats.
    """
    sample = np.append(np.repeat([0.0, 1.0, 2.0, 3.0], 100), extra)
    expected = ref.discrete_shannon(np.unique(sample, return_counts=True)[1])
    assert float(entropies.ESTIMATORS[name](_graph(sample))) == pytest.approx(expected, abs=DISCRETE_TOL)


SCALE_REASON = (
    "The kernel estimators depend on the unit of the values. The bandwidth selector of KDEpy works "
    "on a grid that reaches 6 units beyond the data and the kernel is truncated at a density of 1e-3, both in "
    "absolute terms, so H(c X) - log c is not constant: for 200 normal values it is 1.5 nats low at c = 0.01 "
    "and 0.24 nats high at c = 1000"
)


@pytest.mark.parametrize(
    "name",
    [
        "vasicek",
        "van_es",
        "ebrahimi",
        "correa",
        "kozachenko",
        "renyi",
        pytest.param("kde_plugin", marks=pytest.mark.xfail(strict=True, reason=SCALE_REASON)),
        pytest.param("kde_renyi", marks=pytest.mark.xfail(strict=True, reason=SCALE_REASON)),
    ],
)
@pytest.mark.parametrize("scale", [0.01, 1000.0])
def test_entropy_shifts_by_log_c_under_a_change_of_scale(name, scale):
    """Differential entropy obeys ``H(c X) = H(X) + log c``; so does every reference estimator, exactly."""
    estimator = entropies.ESTIMATORS[name]
    shifted = float(estimator(_graph(scale * NORMAL_200))) - math.log(scale)
    assert shifted == pytest.approx(float(estimator(_graph(NORMAL_200))), abs=JITTER_TOL)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="For a bandwidth above about 400 the Gaussian kernel never reaches the density 1e-3 at "
    "which KDEpy truncates it, and the three kernel estimators raise 'Unable to solve for support numerically'",
)
@pytest.mark.parametrize("name", ["kde_plugin", "kde_renyi", "kde_tsallis"])
def test_kernel_estimators_accept_widely_spread_values(name):
    """A sample with a spread of a few thousand has the entropy of the unit sample plus ``log c``."""
    shifted = float(entropies.ESTIMATORS[name](_graph(3000.0 * NORMAL_200)))
    assert math.isfinite(shifted)
