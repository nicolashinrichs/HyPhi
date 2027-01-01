"""
Defining properties of the surrogate generators, checked with independent reference quantities.

The reference (``tests/reference/null_models.py``) computes the quantities that a surrogate keeps from
their defining sums: the amplitudes of the Fourier coefficients, the circular autocorrelation, and
whether a permutation is a derangement. Each generator of ``hyphi.null_models`` is run on seeded
input. Amplitudes are compared relative to the largest amplitude of the channel and autocorrelations
relative to its power; ``TOL = 1e-12`` leaves room for another transform library.
"""

import logging
from collections import Counter

import networkx as nx
import numpy as np
import pytest
from hyphi import null_models

from .reference import null_models as ref
from .reference.cases import Tally, random_weights, to_networkx

TOL = 1e-12
LENGTHS = (31, 32, 64, 65)  # odd and even, so that the Nyquist coefficient is covered
UNCORRELATED = 0.3  # correlation of two series of 256 samples with independent phases stays below this
CHI_SQUARE_8_AT_0_999 = 26.1  # 0.999 quantile of the chi-square distribution with 8 degrees of freedom


def _signals(length, seed):
    """Three channels with a slow drift and a non-zero mean each."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(3, length)).cumsum(axis=1) + 3 * rng.normal(size=(3, 1))


def _compare_spectra(tally, original, surrogate):
    """Tally every Fourier amplitude of a surrogate against the original, relative to the largest one."""
    before = ref.amplitude_spectrum(original)
    for a, b in zip(ref.amplitude_spectrum(surrogate) / before.max(), before / before.max(), strict=True):
        tally.scalar(a, b)


def _compare_autocorrelations(tally, original, surrogate):
    """Tally the circular autocorrelation of a surrogate against the original at every lag, relative to the power."""
    power = float(np.sum(np.asarray(original) ** 2))
    before, after = ref.circular_autocorrelation(original), ref.circular_autocorrelation(surrogate)
    for a, b in zip(after / power, before / power, strict=True):
        tally.scalar(a, b)


# --- the reference against closed forms -------------------------------------------------------------


def test_reference_spectrum_and_autocorrelation_of_known_series():
    """A cosine has one spectral line, and the autocorrelation at lag 0 is the sum of squares."""
    t = np.arange(16)
    amplitude = ref.amplitude_spectrum(np.cos(2 * np.pi * 3 * t / 16))
    assert amplitude[3] == pytest.approx(8.0, abs=TOL)
    assert np.delete(amplitude, 3) == pytest.approx(0.0, abs=TOL)
    assert ref.amplitude_spectrum(np.full(9, 2.5))[0] == pytest.approx(22.5, abs=TOL)

    series = np.array([1.0, 2.0, 0.0, -1.0])
    assert ref.circular_autocorrelation(series) == pytest.approx([6.0, 1.0, -4.0, 1.0], abs=TOL)
    assert ref.circular_shift_of(series, np.roll(series, 3)) == [3]


def test_reference_derangements_are_counted_two_ways():
    """Listing all permutations and the recurrence ``D_n = (n - 1)(D_{n-1} + D_{n-2})`` give 1, 0, 1, 2, 9, 44, 265."""
    counts = [ref.count_derangements(n) for n in range(7)]
    assert counts == [1, 0, 1, 2, 9, 44, 265]
    assert counts == [len(ref.all_derangements(n)) for n in range(7)]
    assert ref.is_derangement([1, 2, 0])
    assert not ref.is_derangement([1, 0, 2])
    assert not ref.is_derangement([1, 1, 0])


# --- signal surrogates ------------------------------------------------------------------------------


@pytest.mark.parametrize("length", LENGTHS)
def test_phase_randomisation_keeps_each_amplitude_spectrum(length, record_property):
    """Every Fourier amplitude of every channel is kept, and with it the circular autocorrelation and the mean."""
    spectra, autocorrelations = Tally("amplitude_spectrum"), Tally("circular_autocorrelation")
    for seed in range(3):
        signals = _signals(length, seed)
        surrogate = null_models.phase_randomize(signals, rng=np.random.default_rng(100 + seed))
        assert surrogate.shape == signals.shape
        assert not np.allclose(surrogate, signals)
        for channel, randomised in zip(signals, surrogate, strict=True):
            _compare_spectra(spectra, channel, randomised)
            _compare_autocorrelations(autocorrelations, channel, randomised)
            assert randomised.mean() == pytest.approx(channel.mean(), abs=TOL * np.abs(channel).max())
    assert spectra.report(record_property) <= TOL
    assert autocorrelations.report(record_property) <= TOL


def test_phase_randomisation_accepts_a_single_series(record_property):
    """A one-dimensional input gives a one-dimensional surrogate with the same amplitudes."""
    series = _signals(50, 7)[0]
    surrogate = null_models.phase_randomize(series, rng=np.random.default_rng(1))
    assert surrogate.shape == series.shape
    tally = Tally("amplitude_spectrum")
    _compare_spectra(tally, series, surrogate)
    assert tally.report(record_property) <= TOL


def test_phase_randomisation_is_done_per_channel():
    """Each channel gets its own phases, so two identical channels come out nearly uncorrelated.

    The multivariate surrogate of Prichard and Theiler (1994) adds the same phases to every channel and
    would keep the correlation at 1.
    """
    series = np.random.default_rng(0).normal(size=256)
    surrogate = null_models.phase_randomize(np.vstack([series, series]), rng=np.random.default_rng(1))
    assert abs(np.corrcoef(surrogate)[0, 1]) < UNCORRELATED


@pytest.mark.parametrize("min_shift", [1, 3])
def test_circular_shift_is_a_rotation_and_keeps_the_autocorrelation(min_shift, record_property):
    """Each channel is rotated by an offset in ``[min_shift, T - min_shift)``, which keeps values and spectrum."""
    spectra, autocorrelations = Tally("amplitude_spectrum"), Tally("circular_autocorrelation")
    for length in (16, 31, 64):
        for seed in range(3):
            signals = np.random.default_rng(seed).normal(size=(3, length))
            rng = np.random.default_rng(7 + seed)
            surrogate = null_models.circular_time_shift(signals, min_shift=min_shift, rng=rng)
            for channel, shifted in zip(signals, surrogate, strict=True):
                (offset,) = ref.circular_shift_of(channel, shifted)
                assert min_shift <= offset < length - min_shift
                assert np.array_equal(np.sort(shifted), np.sort(channel))
                _compare_autocorrelations(autocorrelations, channel, shifted)
                _compare_spectra(spectra, channel, shifted)
    assert autocorrelations.report(record_property) <= TOL
    assert spectra.report(record_property) <= TOL


def test_circular_shift_refuses_a_series_that_is_too_short():
    """No offset in ``[min_shift, T - min_shift)`` exists when ``2 * min_shift >= T``."""
    with pytest.raises(ValueError, match="too short"):
        null_models.circular_time_shift(np.zeros((2, 6)), min_shift=3)
    assert null_models.circular_time_shift(np.arange(5.0), rng=np.random.default_rng(0)).shape == (5,)


def test_surrogate_stack_draws_independent_surrogates(record_property):
    """Every layer of the stack keeps the amplitudes, and the layers differ from each other."""
    signals = _signals(32, 4)
    stack = null_models.generate_surrogate_stack(signals, n_surrogates=4, rng=np.random.default_rng(2))
    assert stack.shape == (4, *signals.shape)
    assert not np.allclose(stack[0], stack[1])
    tally = Tally("amplitude_spectrum")
    for layer in stack:
        _compare_spectra(tally, signals[0], layer[0])
    assert tally.report(record_property) <= TOL


# --- derangements and pseudo-dyads -------------------------------------------------------------------


def test_random_derangement_has_no_fixed_point():
    """For every size from 2 to 39 and 20 draws each, the result is a permutation without a fixed point."""
    rng = np.random.default_rng(0)
    for n in range(2, 40):
        for _ in range(20):
            assert ref.is_derangement(null_models._random_derangement(n, rng))
    assert null_models._random_derangement(1, rng).tolist() == [0]
    assert null_models._random_derangement(0, rng).tolist() == []


def test_random_derangement_reaches_every_derangement_equally_often():
    """All 9 derangements of four elements occur, with counts that a uniform draw explains.

    The statistic is the chi-square distance from equal counts with 8 degrees of freedom; 26.1 is
    its 0.999 quantile. The draw is seeded, so the test cannot fail by chance.
    """
    rng = np.random.default_rng(0)
    draws = 9000
    counts = Counter(tuple(null_models._random_derangement(4, rng).tolist()) for _ in range(draws))
    assert set(counts) == set(ref.all_derangements(4))
    expected = draws / ref.count_derangements(4)
    assert sum((count - expected) ** 2 / expected for count in counts.values()) < CHI_SQUARE_8_AT_0_999


def test_random_derangement_falls_back_to_a_rotation(caplog):
    """Without any random try left the result is still a derangement, and a warning says it is not random."""
    with caplog.at_level(logging.WARNING, logger="hyphi.null_models"):
        fallback = null_models._random_derangement(5, np.random.default_rng(0), max_tries=0)
    assert ref.is_derangement(fallback)
    assert "deterministic rotation" in caplog.text


@pytest.mark.parametrize("shape", [(6, 2, 20), (6, 2, 3, 20), (2, 2, 20)])
def test_subject_swap_moves_the_second_subject_to_another_dyad(shape):
    """The first subject of each dyad stays, and the second ones are moved by a derangement of the dyads."""
    data = np.random.default_rng(1).normal(size=shape)
    swapped = null_models.dyad_subject_swap(data, rng=np.random.default_rng(2))
    assert np.array_equal(swapped[:, 0], data[:, 0])
    source = [next(j for j in range(shape[0]) if np.array_equal(swapped[i, 1], data[j, 1])) for i in range(shape[0])]
    assert ref.is_derangement(source)


def test_label_shuffles_keep_the_label_counts():
    """A shuffle permutes labels: the counts are kept overall, and within each dyad for the condition shuffle."""
    rng = np.random.default_rng(3)
    dyads = np.repeat(np.arange(5), 12)
    conditions = np.tile(np.repeat(["rest", "task", "talk"], 4), 5)
    trials = np.tile(np.repeat(np.arange(3), 4), 5)

    shuffled = null_models.dyad_label_shuffle(dyads, rng=rng)
    assert Counter(shuffled.tolist()) == Counter(dyads.tolist())

    free = null_models.condition_label_shuffle_within_dyad(conditions, dyads, rng=rng)
    blocked = null_models.condition_label_shuffle_within_dyad(conditions, dyads, trial_labels=trials, rng=rng)
    for dyad in range(5):
        mask = dyads == dyad
        assert Counter(free[mask].tolist()) == Counter(conditions[mask].tolist())
        assert Counter(blocked[mask].tolist()) == Counter(conditions[mask].tolist())
        for trial in range(3):  # a trial keeps one label for all its windows
            assert np.unique(blocked[mask & (trials == trial)]).size == 1
    assert not np.array_equal(free, conditions)


# --- graph surrogates --------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_rewiring_keeps_every_degree(seed):
    """A double-edge swap leaves each node's degree unchanged (Maslov and Sneppen 2002) and the graph simple."""
    weights = random_weights(24, 0.25, seed, weighted=False)
    graph = to_networkx(weights)
    rewired = null_models.degree_preserving_rewire(graph, rng=np.random.default_rng(seed))
    assert [rewired.degree(node) for node in range(24)] == (weights > 0).sum(axis=1).tolist()
    assert nx.number_of_selfloops(rewired) == 0
    assert set(rewired.edges()) != set(graph.edges())


@pytest.mark.parametrize("seed", range(4))
def test_configuration_model_never_exceeds_a_degree(seed):
    """Self-loops and parallel edges are removed, so a realised degree is at most the degree of the input."""
    weights = random_weights(24, 0.25, seed, weighted=False)
    graph = to_networkx(weights)
    surrogate = null_models.configuration_model_null(graph, rng=np.random.default_rng(seed))
    assert set(surrogate.nodes()) == set(graph.nodes())
    assert nx.number_of_selfloops(surrogate) == 0
    assert all(surrogate.degree(node) <= graph.degree(node) for node in graph)
    assert surrogate.number_of_edges() > graph.number_of_edges() / 2


# --- where the package and the definition differ ----------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="A swap keeps the weight on every edge it does not touch and puts none on the new ones, as the "
    "docstring says; the curvature functions then raise or read a missing weight as 1",
)
def test_rewired_graph_has_one_kind_of_edge():
    """The surrogate is defined by the degrees alone, so its edges all carry a weight or none does."""
    graph = to_networkx(random_weights(24, 0.25, seed=0))
    rewired = null_models.degree_preserving_rewire(graph, n_swaps=5, rng=np.random.default_rng(0))
    weighted = ["weight" in data for _u, _v, data in rewired.edges(data=True)]
    assert all(weighted) or not any(weighted)
