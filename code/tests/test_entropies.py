"""
Known-Answer Tests for Entropy Estimation.

Tests entropy estimators against analytically known values
using synthetic distributions.
"""

# %% Import
import networkx as nx
import numpy as np
import pytest
from hyphi.analyses import compute_entropy
from hyphi.modeling.entropies import (
    _CONTENTLESS_ENTROPY,
    entropy_kde_plugin,
    entropy_vasicek,
    get_estimator,
    get_quantiles,
    vec_entropy,
    vec_quantiles,
)

# The estimators of the curvature distribution (all but von_neumann).
ALL_ESTIMATOR_NAMES = [
    "vasicek",
    "van_es",
    "ebrahimi",
    "correa",
    "kde_plugin",
    "kozachenko",
    "renyi",
    "tsallis",
    "histogram",
    "kde_renyi",
    "kde_tsallis",
]


def _graph_with_curvatures(curvatures):
    """Build a path graph and set each edge's formanCurvature from the given values."""
    n_edges = len(curvatures)
    G = nx.path_graph(n_edges + 1)
    for idx, (u, v) in enumerate(G.edges()):
        G[u][v]["formanCurvature"] = curvatures[idx]
    return G


# %% Set global vars & paths >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
pass

# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


class TestEntropyEstimation:
    """Tests for differential entropy estimators."""

    def _make_graph_with_known_curvatures(self, curvatures):
        """Helper: build a graph and manually set curvature values.

        Creates a path graph and overrides edge curvatures with provided values.
        """
        import networkx as nx

        n_edges = len(curvatures)
        G = nx.path_graph(n_edges + 1)

        for idx, (u, v) in enumerate(G.edges()):
            G[u][v]["formanCurvature"] = curvatures[idx]

        return G

    def test_vasicek_uniform_distribution(self):
        """Uniform[0,1] → theoretical entropy = 0.
        Vasicek estimate should be close to 0.
        """
        np.random.seed(42)
        curvatures = np.random.uniform(0, 1, 500)
        G = self._make_graph_with_known_curvatures(curvatures)
        H = entropy_vasicek(G)
        # Uniform[0,1] has differential entropy = ln(1) = 0
        assert abs(H - 0.0) < 0.3  # generous tolerance for finite sample

    def test_vasicek_gaussian_distribution(self):
        """N(0,1) → theoretical entropy ≈ 1.4189 (½ ln(2πe)).
        Check Vasicek estimate is in the right ballpark.
        """
        np.random.seed(42)
        curvatures = np.random.randn(1000)
        G = self._make_graph_with_known_curvatures(curvatures)
        H = entropy_vasicek(G)
        expected = 0.5 * np.log(2 * np.pi * np.e)  # ≈ 1.4189
        assert abs(H - expected) < 0.3

    def test_kde_plugin_gaussian(self):
        """KDE plugin on N(0,1) should approximate ½ ln(2πe)."""
        np.random.seed(42)
        curvatures = np.random.randn(1000)
        G = self._make_graph_with_known_curvatures(curvatures)
        H = entropy_kde_plugin(G)
        expected = 0.5 * np.log(2 * np.pi * np.e)
        assert abs(H - expected) < 0.3


class TestQuantiles:
    """Tests for quantile extraction."""

    def _make_graph_with_known_curvatures(self, curvatures):
        import networkx as nx

        n_edges = len(curvatures)
        G = nx.path_graph(n_edges + 1)
        for idx, (u, v) in enumerate(G.edges()):
            G[u][v]["formanCurvature"] = curvatures[idx]
        return G

    def test_quantiles_symmetric_distribution(self):
        """For a symmetric distribution centred at 0, median should be ≈ 0."""
        np.random.seed(42)
        curvatures = np.random.randn(1000)
        G = self._make_graph_with_known_curvatures(curvatures)
        qs = get_quantiles(G, qs=[0.25, 0.5, 0.75])
        assert abs(qs[1]) < 0.15  # median near 0

    def test_vec_quantiles(self):
        """vec_quantiles should work on multiple graphs."""
        np.random.seed(42)
        G1 = self._make_graph_with_known_curvatures(np.random.randn(200))
        G2 = self._make_graph_with_known_curvatures(np.random.randn(200))
        result = vec_quantiles([G1, G2], qs=[0.5])
        assert result.shape == (2, 1)

    def test_edge_poor_graph_returns_nan_sentinel(self):
        """A graph without edges gives NaN for every quantile (issue #102)."""
        empty = nx.empty_graph(5)  # 5 nodes, no edges -> empty curvature distribution
        qs = [0.1, 0.25, 0.5, 0.75, 0.9]

        result = get_quantiles(empty, qs=qs)
        assert result.shape == (len(qs),)
        assert np.all(np.isnan(result))

        # vec_quantiles gives this graph a row of NaN.
        good = self._make_graph_with_known_curvatures(np.random.randn(50))
        stacked = vec_quantiles([empty, good], qs=qs)
        assert stacked.shape == (2, len(qs))
        assert np.all(np.isnan(stacked[0]))
        assert np.all(np.isfinite(stacked[1]))


class TestVecEntropy:
    """Tests for vectorised entropy."""

    def _make_graph_with_known_curvatures(self, curvatures):
        import networkx as nx

        n_edges = len(curvatures)
        G = nx.path_graph(n_edges + 1)
        for idx, (u, v) in enumerate(G.edges()):
            G[u][v]["formanCurvature"] = curvatures[idx]
        return G

    def test_vec_entropy_returns_array(self):
        """vec_entropy should return an ndarray of length n_graphs."""
        np.random.seed(42)
        graphs = [self._make_graph_with_known_curvatures(np.random.randn(100)) for _ in range(3)]
        result = vec_entropy(graphs, estimator=entropy_vasicek)
        assert result.shape == (3,)
        assert np.all(np.isfinite(result))


class TestEstimatorRegistry:
    """Every estimator can be called by name, also through compute_entropy."""

    @pytest.mark.parametrize("name", ALL_ESTIMATOR_NAMES)
    def test_each_estimator_runs_and_is_finite(self, name):
        """Every registered estimator runs on a Gaussian curvature distribution and is finite."""
        rng = np.random.default_rng(0)
        G = _graph_with_curvatures(rng.standard_normal(400))
        H = get_estimator(name)(G)
        assert np.isfinite(H)

    def test_compute_entropy_reaches_every_estimator(self):
        """compute_entropy dispatches to every registered estimator and to the kde alias."""
        rng = np.random.default_rng(1)
        G = _graph_with_curvatures(rng.standard_normal(400))
        for name in [*ALL_ESTIMATOR_NAMES, "kde"]:
            out = compute_entropy([G], method=name)
            assert out.shape == (1,)
            assert np.isfinite(out[0])

    def test_unknown_method_raises(self):
        """An unknown estimator name raises a ValueError, here and in compute_entropy."""
        rng = np.random.default_rng(2)
        G = _graph_with_curvatures(rng.standard_normal(50))
        with pytest.raises(ValueError, match="Unknown entropy method"):
            get_estimator("not_a_method")
        with pytest.raises(ValueError, match="Unknown entropy method"):
            compute_entropy([G], method="not_a_method")


class TestDegenerateInput:
    """Too few values give 0.0, a constant distribution about 0, and ties a finite value."""

    @pytest.mark.parametrize("name", ALL_ESTIMATOR_NAMES)
    def test_single_value_is_contentless(self, name):
        """A graph with one edge gives 0.0."""
        G = _graph_with_curvatures([1.0])
        assert get_estimator(name)(G) == _CONTENTLESS_ENTROPY

    @pytest.mark.parametrize("name", ALL_ESTIMATOR_NAMES)
    def test_empty_is_contentless(self, name):
        """A graph without edges gives 0.0."""
        G = nx.Graph()
        assert get_estimator(name)(G) == _CONTENTLESS_ENTROPY

    @pytest.mark.parametrize("name", ALL_ESTIMATOR_NAMES)
    @pytest.mark.parametrize("n_samples", [2, 3, 4])
    def test_too_few_samples_are_contentless(self, name, n_samples):
        """Fewer than k + 1 = 5 values, too few for the kNN estimators, give 0.0 for every estimator."""
        G = _graph_with_curvatures([1.0 + i for i in range(n_samples)])
        assert get_estimator(name)(G) == _CONTENTLESS_ENTROPY

    @pytest.mark.parametrize("name", ALL_ESTIMATOR_NAMES)
    def test_constant_curvatures_read_as_minimum(self, name):
        """The entropy of a constant distribution is about 0."""
        G = _graph_with_curvatures([2.0] * 30)
        value = float(get_estimator(name)(G))
        assert np.isfinite(value)
        # kde_tsallis gives about -1.44
        assert abs(value) < 2.0

    @pytest.mark.parametrize("name", ALL_ESTIMATOR_NAMES)
    def test_few_distinct_integer_curvatures_are_finite(self, name):
        """Few distinct integers with many ties, as on graphs close to a lattice, give finite values (issue #28)."""
        rng = np.random.default_rng(0)
        curvatures = rng.choice([-9.0, -8.0, -7.0], size=60).tolist()
        G = _graph_with_curvatures(curvatures)
        value = float(get_estimator(name)(G))
        assert np.isfinite(value)

    @pytest.mark.parametrize("name", ALL_ESTIMATOR_NAMES)
    def test_constant_below_disordered(self, name):
        """The entropy of a constant distribution is not above that of a wide one."""
        rng = np.random.default_rng(1)
        ordered = _graph_with_curvatures([3.0] * 60)
        disordered = _graph_with_curvatures(rng.integers(-12, 5, size=60).astype(float).tolist())
        assert float(get_estimator(name)(ordered)) <= float(get_estimator(name)(disordered)) + 1e-9


class TestNewEntropyNotions:
    """Known values of the von Neumann, histogram, KDE Renyi and KDE Tsallis entropies and of the series measures."""

    @pytest.mark.parametrize("n", [4, 5, 10, 20])
    def test_von_neumann_complete_graph(self, n):
        """The complete graph K_n has von Neumann entropy exactly log(n - 1)."""
        from hyphi.modeling.entropies import entropy_von_neumann

        assert entropy_von_neumann(nx.complete_graph(n)) == pytest.approx(np.log(n - 1), abs=1e-9)

    def test_von_neumann_edgeless_is_contentless(self):
        """A graph without edges gives 0.0."""
        from hyphi.modeling.entropies import entropy_von_neumann

        assert entropy_von_neumann(nx.empty_graph(5)) == _CONTENTLESS_ENTROPY

    @pytest.mark.parametrize("k", [4, 8, 16])
    def test_histogram_uniform_recovers_log_k(self, k):
        """A near-uniform distribution over k integer values has histogram entropy ~ log k."""
        from hyphi.modeling.entropies import entropy_histogram

        rng = np.random.default_rng(0)
        G = _graph_with_curvatures(rng.integers(0, k, size=4000).astype(float))
        assert entropy_histogram(G) == pytest.approx(np.log(k), abs=0.1)

    @pytest.mark.parametrize("k", [16, 32, 64])
    def test_histogram_wide_integer_range_small_n(self, k):
        """One bin per integer gives log k also on a wide range, where the "auto" rule of NumPy merges integers."""
        from hyphi.modeling.entropies import entropy_histogram

        rng = np.random.default_rng(0)
        # 50 samples of each of k integers.
        values = np.repeat(np.arange(k, dtype=float), 50)
        rng.shuffle(values)
        assert entropy_histogram(_graph_with_curvatures(values)) == pytest.approx(np.log(k), abs=0.1)

    def test_kde_renyi_gaussian_matches_analytic(self):
        """KDE Renyi-2 of a standard Gaussian equals -log(1/(2*sqrt(pi)))."""
        from hyphi.modeling.entropies import entropy_kde_renyi

        rng = np.random.default_rng(1)
        G = _graph_with_curvatures(rng.normal(0.0, 1.0, 4000))
        analytic = -np.log(1.0 / (2.0 * np.sqrt(np.pi)))
        assert entropy_kde_renyi(G, order=2) == pytest.approx(analytic, abs=0.1)

    def test_kde_tsallis_gaussian_matches_analytic(self):
        """KDE Tsallis-2 of a standard Gaussian equals 1 - 1/(2*sqrt(pi))."""
        from hyphi.modeling.entropies import entropy_kde_tsallis

        rng = np.random.default_rng(2)
        G = _graph_with_curvatures(rng.normal(0.0, 1.0, 4000))
        analytic = 1.0 - 1.0 / (2.0 * np.sqrt(np.pi))
        assert entropy_kde_tsallis(G, order=2) == pytest.approx(analytic, abs=0.1)

    def test_kde_renyi_order_one_is_shannon(self):
        """At order 1 the KDE Renyi estimator reduces to the Shannon plugin."""
        from hyphi.modeling.entropies import entropy_kde_plugin, entropy_kde_renyi

        rng = np.random.default_rng(3)
        G = _graph_with_curvatures(rng.normal(0.0, 1.0, 1000))
        assert entropy_kde_renyi(G, order=1) == pytest.approx(entropy_kde_plugin(G), abs=1e-9)

    def test_permutation_entropy_bounds(self):
        """Monotone series -> 0; i.i.d. series -> ~log(order!)."""
        from hyphi.modeling.entropies import permutation_entropy

        rng = np.random.default_rng(4)
        assert permutation_entropy(np.arange(50.0), order=3) == pytest.approx(0.0, abs=1e-9)
        assert permutation_entropy(rng.normal(size=4000), order=3) == pytest.approx(np.log(6), abs=0.05)

    def test_sample_entropy_regular_vs_irregular(self):
        """Constant series -> 0; an irregular series scores higher than a regular one."""
        from hyphi.modeling.entropies import sample_entropy

        rng = np.random.default_rng(5)
        assert sample_entropy(np.ones(100)) == 0.0
        regular = sample_entropy(np.tile([0.0, 1.0], 100))
        irregular = sample_entropy(rng.normal(size=300))
        assert irregular > regular

    def test_new_estimators_finite_across_transition(self):
        """These four estimators are finite over a small-world sweep."""
        from hyphi.modeling.graph_curvatures import compute_frc_vec
        from hyphi.simulation.graph_simulations import gen_tv_sw

        _, graphs = gen_tv_sw(80, 8, 8, -4, 0)
        curvature_graphs = compute_frc_vec(graphs)
        for name in ("von_neumann", "histogram", "kde_renyi", "kde_tsallis"):
            values = np.array([float(get_estimator(name)(g)) for g in curvature_graphs])
            assert np.all(np.isfinite(values))


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
