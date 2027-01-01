"""
Documented invariances of the curvature read-outs, checked against the reference implementations.

Gain: ``docs/gain-invariance.md`` lists the read-outs that do not change when every edge weight is
multiplied by the same ``c > 0``, and those that do. For an invariant read-out the package value on
the scaled graph is compared with the reference value on the unscaled graph; for the others both
sides take the scaled graph, and the value must have moved. A cut-off on phase-locking values takes
phases and no weights, so there the gain is expressed by the cut-off: values times ``c`` reach a
cut-off ``t`` where the values themselves reach ``t / c``.

Relabelling: the package value on a relabelled and reshuffled graph is compared with the reference
value on the original weight matrix.

The tolerances are those of ``test_reference_forman.py`` and ``test_reference_ollivier.py``.
"""

import math
import multiprocessing as mp
from functools import cache
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
from hyphi import backends
from hyphi.analyses import build_sliding_window_graphs, prune_graph_by_weight
from hyphi.benchmarks import curvature_entropy_matrix
from hyphi.modeling import entropies, graph_curvatures
from hyphi.modeling.curvatures import compute_forman_curvature
from hyphi.modeling.graph_curvatures import compute_afrc, compute_frc, compute_orc, extract_curvatures, get_orc
from hyphi.modeling.ricci_flow_analysis import build_merged_plv_graph
from hyphi.modeling.windowing import build_graphs_from_matrices
from hyphi.simulation.interbrain_noise import augmented_forman, bipartite_threshold, proportional_threshold
from hyphi.spectral.laplace import eigen_in_time

from .reference import forman, ollivier, phase_locking
from .reference.cases import Tally, edge_values, random_weights, to_networkx

FORMAN_TOL = 1e-12
ORC_TOL = 1e-9
PLV_TOL = 1e-12  # both sides average 120 terms of modulus 1
CHANGED = 1e-2  # a read-out that depends on the gain moves by more than this
GAINS = (0.05, 0.5, 3.0, 40.0)
FORMAN = "formanCurvature"
ORC = "ricciCurvature"
CUT_OFF = 0.5  # absolute threshold on the weights
CLEAR_OF_THE_CUT_OFF = 1e-6  # no phase-locking value of the test series is this close to a cut-off
BEYOND_THE_LENGTH_CUT_OFF = 1e8  # gain at which every 1 / w length is below the 1e-7 of GraphRicciCurvature
LARGE_GRAPH_TOL = 1e-3  # largest change of the entropy when a gain redraws the jitter on 8128 values

# Weighted graphs of 8 to 10 nodes, two connected and one disconnected; weights in [0.2, 0.95].
GRAPHS = [random_weights(8 + seed, 0.5, seed, low=0.2, high=0.95, connected=seed != 2) for seed in range(3)]  # noqa: PLR2004
# Estimators that break ties with the seeded jitter ("kde" is another name of "kde_plugin").
JITTERED = sorted(set(entropies.ESTIMATORS) - {"kde", "von_neumann", "histogram"})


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


@cache
def _ollivier(index, metric, masses=(0.5, math.e, 0.0), gain=1.0):
    """Compute the reference Ollivier-Ricci curvature of test graph ``index``, dividing by the edge length."""
    lengths = ollivier.edge_lengths(gain * GRAPHS[index], metric)
    return ollivier.ollivier_ricci(lengths, *masses, denominator="edge")


def _frc(method, face_weight):
    return lambda graph, _weights: edge_values(compute_frc(graph, method=method, face_weight=face_weight), FORMAN)


def _backend(name, method, face_weight="area"):
    def run(graph, _weights):
        annotated = backends.forman_curvature(graph, method, backend=name, annotate=True, face_weight=face_weight)
        return edge_values(annotated, FORMAN)

    return run


def _matrix(face_weight):
    def run(_graph, weights):
        ei, ej, curvature = augmented_forman(weights, face_weight)
        return {(int(i), int(j)): float(k) for i, j, k in zip(ei, ej, curvature, strict=True)}

    return run


def _distance_helper(_graph, weights):
    """``compute_forman_curvature`` with a threshold that keeps every edge at every gain."""
    return edge_values(compute_forman_curvature(weights, np.inf)[1], FORMAN)


def _largest_move(values, others):
    """Largest absolute difference between two dictionaries of edge values."""
    return max(abs(value - others[edge]) for edge, value in values.items())


# The Forman rows of the first table of docs/gain-invariance.md: (entry point, face weight of the reference).
INVARIANT_FORMAN = [
    pytest.param(_frc("1d", "area"), None, id="compute_frc-1d"),
    pytest.param(_backend("numpy", "1d"), None, id="backend-numpy-1d"),
    pytest.param(_backend("networkx", "1d"), None, id="backend-networkx-1d"),
    pytest.param(_frc("augmented", "area"), "area", id="compute_frc-augmented-area"),
    pytest.param(lambda g, _w: edge_values(compute_afrc(g), FORMAN), "area", id="compute_afrc-area"),
    pytest.param(_backend("numpy", "augmented"), "area", id="backend-numpy-augmented-area"),
    pytest.param(_backend("networkx", "augmented"), "area", id="backend-networkx-augmented-area"),
    pytest.param(_matrix("area"), "area", id="augmented_forman-area"),
    pytest.param(_distance_helper, "area", id="compute_forman_curvature-area"),
]
# The Ollivier row: lengths 1 / w (or w) with masses that do not depend on the lengths.
INVARIANT_MASSES = [
    pytest.param((0.5, math.e, 0.0), id="exp_power0"),
    pytest.param((0.5, 3.0, 0.0), id="exp_power0-base3"),
    pytest.param((0.3, 1.0, 2.0), id="base1"),
]


# --- invariant under a uniform gain ----------------------------------------------------------------


@pytest.mark.parametrize(("entry_point", "face_weight"), INVARIANT_FORMAN)
def test_forman_read_out_is_gain_invariant(entry_point, face_weight, record_property):
    """1d Forman-Ricci and area-face augmented Forman-Ricci curvature give the unscaled reference value."""
    tally = Tally("forman_ricci")
    for weights in GRAPHS:
        expected = forman.forman_ricci(weights, face_weight)
        for gain in GAINS:
            tally.edges(entry_point(to_networkx(gain * weights), gain * weights), expected)
    assert tally.report(record_property) <= FORMAN_TOL


@pytest.mark.parametrize("metric", ["inverse", "raw"])
@pytest.mark.parametrize("masses", INVARIANT_MASSES)
@pytest.mark.usefixtures("one_process")
def test_ollivier_read_out_is_gain_invariant(metric, masses, record_property):
    """With equal neighbour masses and exact transport the curvature is that of the unscaled graph.

    The three mass settings all give equal neighbour masses, so the reference is the lazy walk with
    the same ``alpha`` on the unscaled graph.
    """
    alpha, base, exp_power = masses
    settings = {"alpha": alpha, "base": base, "exp_power": exp_power, "metric": metric}
    tally = Tally("ollivier_ricci")
    for index, weights in enumerate(GRAPHS):
        expected = _ollivier(index, metric, (alpha, math.e, 0.0))
        for gain in GAINS:
            graph = to_networkx(gain * weights)
            for method in ("OTD", "OTDSinkhornMix"):
                tally.edges(edge_values(compute_orc(graph, method=method, **settings), ORC), expected)
            tally.edges(edge_values(get_orc(graph, alpha, base, exp_power, metric=metric), ORC), expected)
    assert tally.report(record_property) <= ORC_TOL


@pytest.mark.parametrize("gain", GAINS)
def test_quantiles_and_entropy_of_an_invariant_curvature_do_not_change(gain, record_property):
    """Summaries of a gain-invariant curvature distribution are those of the unscaled reference values."""
    tally = Tally("forman_ricci")
    for weights in GRAPHS:
        expected = forman.forman_ricci(weights, "area")
        annotated, scaled = compute_afrc(to_networkx(weights)), compute_afrc(to_networkx(gain * weights))
        reference_values = [expected[u, v] for u, v in scaled.edges()]
        quantiles = entropies.get_quantiles(scaled, [0.1, 0.25, 0.5, 0.75, 0.9])
        for got, reference in zip(quantiles, np.quantile(reference_values, [0.1, 0.25, 0.5, 0.75, 0.9]), strict=True):
            tally.scalar(got, reference)
        for name in ("kozachenko", "vasicek", "histogram"):
            estimator = entropies.ESTIMATORS[name]
            assert estimator(scaled) == pytest.approx(estimator(annotated), abs=FORMAN_TOL)
    assert tally.report(record_property) <= FORMAN_TOL


@pytest.mark.usefixtures("one_process")
def test_curvature_entropy_matrix_is_gain_invariant():
    """The ``"frc"``, ``"afrc"`` and ``"orc"`` options use the invariant settings, so no entry of the table moves."""
    curvatures, estimators = ("frc", "afrc", "orc"), ("histogram", "kozachenko", "vasicek")
    numbers = ["mean_entropy", "std_entropy", "entropy_range", "transition_x", "frac_finite"]

    def table(gain):
        graphs = [to_networkx(gain * weights) for weights in GRAPHS]
        return curvature_entropy_matrix(graphs, curvatures=curvatures, estimators=estimators)

    unscaled = table(1.0)
    assert len(unscaled) == len(curvatures) * len(estimators)
    assert np.isfinite(unscaled[numbers].to_numpy()).all()
    for gain in GAINS:
        scaled = table(gain)
        assert scaled[["curvature", "entropy"]].equals(unscaled[["curvature", "entropy"]])
        assert np.allclose(scaled[numbers].to_numpy(), unscaled[numbers].to_numpy(), rtol=0, atol=ORC_TOL)


@pytest.mark.parametrize("density", [0.1, 0.3])
def test_proportional_thresholds_commute_with_the_gain(density):
    """Keeping the strongest share of the pairs keeps the same pairs at any gain: ``T(c C) = c T(C)``."""
    rng = np.random.default_rng(5)
    half = 6
    correlations = rng.uniform(-0.3, 0.9, (2 * half, 2 * half))
    correlations = (correlations + correlations.T) / 2
    np.fill_diagonal(correlations, 1.0)

    joint = proportional_threshold(correlations, density)
    rows, columns = np.triu_indices(2 * half, 1)
    strongest = np.argsort(-correlations[rows, columns])[: round(density * rows.size)]
    expected = np.zeros_like(correlations)
    expected[rows[strongest], columns[strongest]] = correlations[rows[strongest], columns[strongest]]
    assert np.array_equal(joint, expected + expected.T)

    between = bipartite_threshold(correlations, half, density)
    block = correlations[:half, half:]
    kept = np.sort(block.ravel())[::-1][: round(density * block.size)]
    assert np.array_equal(np.sort(between[:half, half:][between[:half, half:] > 0])[::-1], kept)
    assert not between[:half, :half].any()
    assert not between[half:, half:].any()

    for gain in GAINS:
        assert np.array_equal(proportional_threshold(gain * correlations, density), gain * joint)
        assert np.array_equal(bipartite_threshold(gain * correlations, half, density), gain * between)


@pytest.mark.parametrize("gain", GAINS)
def test_complete_graph_builders_keep_every_edge_at_any_gain(gain, record_property):
    """A coupling matrix without a threshold gives a complete graph, on which the invariant read-outs ignore a gain.

    The matrix has a diagonal, as a coupling matrix does. ``build_sliding_window_graphs`` turns it
    into self-loops and ``build_graphs_from_matrices`` drops it; no curvature reads it.
    """
    n = 9
    weights = random_weights(n, 1.0, seed=6, low=0.2, high=0.95)
    coupling = gain * (weights + np.eye(n))
    tally = Tally("forman_ricci")
    for graph in (build_sliding_window_graphs(coupling)[0], build_graphs_from_matrices([coupling])[0]):
        assert graph.number_of_edges() - nx.number_of_selfloops(graph) == n * (n - 1) // 2
        tally.edges(edge_values(compute_frc(graph, method="1d"), FORMAN), forman.forman_ricci(weights))
        tally.edges(edge_values(compute_afrc(graph), FORMAN), forman.forman_ricci(weights, "area"))
    assert tally.report(record_property) <= FORMAN_TOL


# --- not invariant, as documented ------------------------------------------------------------------


@pytest.mark.parametrize("gain", GAINS)
def test_unit_faces_grow_with_the_square_of_the_gain(gain, record_property):
    """Each triangle on an edge adds ``w_e^2``, so a gain adds ``(c^2 - 1) * triangles * w_e^2`` and nothing else."""
    tally = Tally("forman_ricci")
    moved = 0.0
    for weights in GRAPHS:
        scaled = edge_values(compute_afrc(to_networkx(gain * weights), face_weight="unit"), FORMAN)
        tally.edges(scaled, forman.forman_ricci(gain * weights, "unit"))
        unscaled = forman.forman_ricci(weights, "unit")
        nbrs = forman.neighbour_sets(weights)
        for (u, v), value in scaled.items():
            growth = (gain**2 - 1) * len(nbrs[u] & nbrs[v]) * weights[u, v] ** 2
            tally.scalar(value - unscaled[u, v], growth)
            moved = max(moved, abs(value - unscaled[u, v]))
    assert tally.report(record_property) <= FORMAN_TOL
    assert moved > CHANGED


@pytest.mark.parametrize("gain", [0.05, 0.5])
@pytest.mark.usefixtures("one_process")
def test_neglog_lengths_shift_with_the_gain(gain, record_property):
    """Lengths ``-log(c w)`` are those of the scaled weights, and the curvature moves."""
    tally = Tally("ollivier_ricci")
    moved = 0.0
    for index, weights in enumerate(GRAPHS):
        scaled = edge_values(compute_orc(to_networkx(gain * weights), method="OTD", metric="neglog"), ORC)
        tally.edges(scaled, _ollivier(index, "neglog", gain=gain))
        moved = max(moved, _largest_move(scaled, _ollivier(index, "neglog")))
    assert tally.report(record_property) <= ORC_TOL
    assert moved > CHANGED


@pytest.mark.parametrize("gain", [2.0, 3.0])
@pytest.mark.usefixtures("one_process")
def test_masses_that_depend_on_the_lengths_move_with_the_gain(gain, record_property):
    """With ``exp_power=2`` and base e the masses follow the scaled lengths, and the curvature moves."""
    masses = (0.5, math.e, 2.0)
    tally = Tally("ollivier_ricci")
    moved = 0.0
    for index, weights in enumerate(GRAPHS):
        scaled = edge_values(compute_orc(to_networkx(gain * weights), exp_power=2.0, method="OTD"), ORC)
        tally.edges(scaled, _ollivier(index, "inverse", masses, gain))
        moved = max(moved, _largest_move(scaled, _ollivier(index, "inverse", masses)))
    assert tally.report(record_property) <= ORC_TOL
    assert moved > CHANGED


@pytest.mark.parametrize("gain", [3.0, 40.0])
@pytest.mark.usefixtures("one_process")
def test_regularised_transport_moves_with_the_gain(gain):
    """The Sinkhorn solver has a fixed regularisation constant, so its curvature depends on the gain."""
    for weights in GRAPHS:
        unscaled = edge_values(compute_orc(to_networkx(weights), method="Sinkhorn"), ORC)
        scaled = edge_values(compute_orc(to_networkx(gain * weights), method="Sinkhorn"), ORC)
        assert _largest_move(scaled, unscaled) > CHANGED


@pytest.mark.usefixtures("one_process")
def test_lengths_below_the_cut_off_of_the_library_read_as_zero_curvature():
    """Invariance needs every length above 1e-7: with all weights above 1e7 every edge reads exactly 0."""
    for index, weights in enumerate(GRAPHS):
        scaled = edge_values(compute_orc(to_networkx(BEYOND_THE_LENGTH_CUT_OFF * weights), method="OTD"), ORC)
        assert set(scaled.values()) == {0.0}
        assert _largest_move(scaled, _ollivier(index, "inverse")) > CHANGED


@pytest.mark.parametrize("gain", GAINS)
def test_laplacian_read_outs_scale_with_the_gain(gain, record_property):
    """Fiedler value and eigengap are multiplied by the gain; the two documented ratios are not."""
    tally = Tally("laplacian_spectrum")
    for weights in GRAPHS[:2]:  # the connected ones, whose Fiedler value is not zero
        strength = weights.sum(axis=1)
        eigenvalues = np.linalg.eigvalsh(np.diag(strength) - weights)  # L = D - A, in ascending order
        fiedler, gaps = (values[0] for values in eigen_in_time(np.array([gain * weights])))
        tally.scalar(fiedler, gain * eigenvalues[1])
        tally.scalar(gaps, gain * (eigenvalues[2] - eigenvalues[1]))
        tally.scalar(gaps / fiedler, (eigenvalues[2] - eigenvalues[1]) / eigenvalues[1])
        tally.scalar(fiedler / (gain * strength).mean(), eigenvalues[1] / strength.mean())
        assert abs(fiedler - eigenvalues[1]) > CHANGED * eigenvalues[1]
    assert tally.report(record_property) <= FORMAN_TOL


@pytest.mark.parametrize("gain", [0.75, 3.0])
def test_an_absolute_threshold_keeps_other_edges_after_a_gain(gain, record_property):
    """A fixed cut-off keeps the edges at or above it, so a gain changes the graph and the curvature on it."""
    tally = Tally("forman_ricci")
    for weights in GRAPHS:
        kept, kept_scaled = (np.where(matrix >= CUT_OFF, matrix, 0.0) for matrix in (weights, gain * weights))
        assert (kept > 0).sum() != (kept_scaled > 0).sum()
        pruned = prune_graph_by_weight(to_networkx(weights), CUT_OFF)
        pruned_scaled = prune_graph_by_weight(to_networkx(gain * weights), CUT_OFF)
        # An invariant read-out on each pruned graph is that of the kept weights, and the two differ.
        curvature, curvature_scaled = (edge_values(compute_afrc(graph), FORMAN) for graph in (pruned, pruned_scaled))
        tally.edges(curvature, forman.forman_ricci(kept, "area"))
        tally.edges(curvature_scaled, forman.forman_ricci(kept_scaled, "area"))
        shared = curvature.keys() & curvature_scaled.keys()
        assert max(abs(curvature[edge] - curvature_scaled[edge]) for edge in shared) > CHANGED
    assert tally.report(record_property) <= FORMAN_TOL


def _phases(seed=1, n=8, samples=120):
    """Phases of ``n`` series that follow one random walk, each with its own amount of phase noise."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=samples).cumsum()
    return common + rng.uniform(0.3, 2.0, size=(n, 1)) * rng.normal(size=(n, samples))


@pytest.mark.parametrize("gain", [0.75, 3.0])
def test_a_phase_locking_cut_off_keeps_other_edges_at_another_coupling_level(gain, record_property):
    """``build_merged_plv_graph`` keeps the pairs whose phase-locking value reaches the cut-off.

    A gain ``c`` on the values with the cut-off fixed keeps the pairs that reach ``cut-off / c``
    without the gain. The graph is then that of another cut-off, and the curvature on it differs.
    Without a cut-off every pair is an edge.
    """
    phases = _phases()
    runs = [phases[:4], phases[4:]]  # the series of two runs are merged into one graph
    locking = phase_locking.phase_locking_value(phases)
    np.fill_diagonal(locking, 0.0)
    values, curvature = Tally("phase_locking_value"), Tally("forman_ricci")
    values.edges(edge_values(build_merged_plv_graph(runs), "weight"), np.where(locking > 0, locking, np.nan))
    read_outs = []
    for cut_off in (CUT_OFF, CUT_OFF / gain):
        assert np.abs(locking - cut_off).min() > CLEAR_OF_THE_CUT_OFF
        kept = np.where(locking >= cut_off, locking, 0.0)
        graph = build_merged_plv_graph(runs, plv_threshold=cut_off)
        values.edges(edge_values(graph, "weight"), np.where(kept > 0, kept, np.nan))
        read_outs.append(edge_values(compute_afrc(graph), FORMAN))
        curvature.edges(read_outs[-1], forman.forman_ricci(kept, "area"))
    fixed, shifted = read_outs
    assert fixed.keys() != shifted.keys()
    assert max(abs(fixed[edge] - shifted[edge]) for edge in fixed.keys() & shifted.keys()) > CHANGED
    assert values.report(record_property) <= PLV_TOL
    assert curvature.report(record_property) <= FORMAN_TOL


# --- entropy under a gain on a large graph -----------------------------------------------------------


@cache
def _complete_graph_entropies(n_gains=12):
    """Compute the default entropy of area-face curvature on a weighted ``K_128``, unscaled and at seeded gains.

    About four gains in five redraw the jitter, so among twelve some do on any platform.
    """
    weights = random_weights(128, 1.0, seed=0)
    gains = np.random.default_rng(1).uniform(0.05, 40.0, n_gains)

    def entropy(matrix):
        graph = backends.forman_curvature(to_networkx(matrix), "augmented", annotate=True)
        return float(entropies.entropy_kozachenko(graph))

    return entropy(weights), [entropy(gain * weights) for gain in gains]


def test_entropy_of_a_large_graph_changes_little_under_a_gain():
    """With 8128 edges a gain can flip a 9-decimal rounding of one curvature value, which redraws the jitter.

    The curvature values still agree to about 1e-12, and the entropy to far better than 1e-3 nats.
    """
    unscaled, scaled = _complete_graph_entropies()
    assert np.abs(np.array(scaled) - unscaled).max() < LARGE_GRAPH_TOL


@pytest.mark.xfail(
    strict=True,
    reason="On a graph of 8128 edges a gain moves some curvature value across a step of the ninth decimal, "
    "the jitter is drawn anew and the entropy changes by 1e-11 to 1e-4 (docs/gain-invariance.md)",
)
def test_entropy_of_a_large_graph_is_unchanged_by_a_gain():
    """The equality that holds on small graphs, at the tolerance used there (1e-12)."""
    unscaled, scaled = _complete_graph_entropies()
    assert np.abs(np.array(scaled) - unscaled).max() <= FORMAN_TOL


# --- relabelling -----------------------------------------------------------------------------------


def _relabelled(weights, seed, names=None):
    """Build the same graph with shuffled node labels, shuffled insertion order and random edge directions."""
    rng = np.random.default_rng(seed)
    n = weights.shape[0]
    labels = [int(k) for k in rng.permutation(n)] if names is None else [names[k] for k in rng.permutation(n)]
    return to_networkx(weights, labels=labels, shuffle=rng), labels


RELABEL_FORMAN = [
    pytest.param(lambda g: compute_frc(g, "1d"), None, id="compute_frc-1d"),
    pytest.param(lambda g: compute_afrc(g, face_weight="unit"), "unit", id="compute_afrc-unit"),
    pytest.param(compute_afrc, "area", id="compute_afrc-area"),
    pytest.param(lambda g: backends.forman_curvature(g, "1d", annotate=True), None, id="backend-numpy-1d"),
    pytest.param(lambda g: backends.forman_curvature(g, "augmented", annotate=True), "area", id="backend-numpy-area"),
]
STRING_LABELS = [f"ch{k:02d}" for k in range(10)]


@pytest.mark.parametrize(("entry_point", "face_weight"), RELABEL_FORMAN)
def test_forman_curvature_follows_its_edge_under_relabelling(entry_point, face_weight, record_property):
    """New integer labels and another edge order leave the value of every edge as it was."""
    tally = Tally("forman_ricci")
    for seed, weights in enumerate(GRAPHS):
        graph, labels = _relabelled(weights, seed)
        tally.edges(edge_values(entry_point(graph), FORMAN, labels), forman.forman_ricci(weights, face_weight))
    assert tally.report(record_property) <= FORMAN_TOL


@pytest.mark.parametrize(("entry_point", "face_weight"), RELABEL_FORMAN)
def test_forman_curvature_accepts_channel_names_as_labels(entry_point, face_weight, record_property):
    """Channel names are ordinary node labels; the values are those of the weight matrix."""
    tally = Tally("forman_ricci")
    for seed, weights in enumerate(GRAPHS):
        graph, labels = _relabelled(weights, seed, STRING_LABELS)
        tally.edges(edge_values(entry_point(graph), FORMAN, labels), forman.forman_ricci(weights, face_weight))
    assert tally.report(record_property) <= FORMAN_TOL


@pytest.mark.parametrize("metric", ollivier.METRICS)
@pytest.mark.parametrize("names", [None, STRING_LABELS], ids=["integers", "names"])
@pytest.mark.usefixtures("one_process")
def test_ollivier_curvature_follows_its_edge_under_relabelling(metric, names, record_property):
    """The same for Ollivier-Ricci curvature, with integer labels and with channel names."""
    tally = Tally("ollivier_ricci")
    for index, weights in enumerate(GRAPHS):
        graph, labels = _relabelled(weights, index, names)
        got = edge_values(compute_orc(graph, method="OTD", metric=metric), ORC, labels)
        tally.edges(got, _ollivier(index, metric))
    assert tally.report(record_property) <= ORC_TOL


def _binary_graph_and_a_relabelled_copy():
    """Unweighted graph of 40 nodes, whose 1d Forman-Ricci curvature takes few distinct integer values."""
    weights = random_weights(40, 0.15, seed=0, weighted=False)
    graph, _labels = _relabelled(weights, 1)
    return compute_frc(to_networkx(weights)), compute_frc(graph)


def test_order_free_summaries_are_unchanged_by_relabelling():
    """The multiset of curvature values, its quantiles and its histogram entropy do not depend on labels."""
    original, relabelled = _binary_graph_and_a_relabelled_copy()
    assert np.array_equal(np.sort(extract_curvatures(original)), np.sort(extract_curvatures(relabelled)))
    quantiles = [0.1, 0.5, 0.9]
    assert np.array_equal(entropies.get_quantiles(original, quantiles), entropies.get_quantiles(relabelled, quantiles))
    assert entropies.entropy_histogram(original) == entropies.entropy_histogram(relabelled)


@pytest.mark.xfail(
    strict=True,
    reason="The tie-breaking jitter is seeded from the curvature values in edge order and applied in that "
    "order, so the entropy of the same multiset of values depends on how the nodes are labelled",
)
@pytest.mark.parametrize("name", JITTERED)
def test_entropy_is_unchanged_by_relabelling(name):
    """An entropy of the curvature distribution is a function of the multiset of values."""
    original, relabelled = _binary_graph_and_a_relabelled_copy()
    estimator = entropies.ESTIMATORS[name]
    assert float(estimator(relabelled)) == pytest.approx(float(estimator(original)), abs=ORC_TOL)
