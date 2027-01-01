"""
Entropy of curvature distributions.

The estimators can be selected by name through ``ESTIMATORS`` and ``get_estimator``:

Of the edge curvatures of one graph:
  - ``vasicek``, ``van_es``, ``ebrahimi``, ``correa``: spacing-based differential entropy (scipy)
  - ``kde_plugin`` (alias ``kde``): KDE-plugin Shannon, ``-E[log f]`` (KDEpy)
  - ``kde_renyi``, ``kde_tsallis``: KDE-plugin Renyi / Tsallis of a given order (KDEpy)
  - ``kozachenko``: Kozachenko-Leonenko kNN differential entropy (infomeasure)
  - ``renyi``, ``tsallis``: kNN Renyi / Tsallis of a given order (infomeasure)
  - ``histogram``: binned Shannon with Miller-Madow bias correction (numpy)
Of the graph itself:
  - ``von_neumann``: entropy of the spectrum of the Laplacian divided by its trace
Of the entropy series over windows (these two are not in ``ESTIMATORS``):
  - ``permutation_entropy``, ``sample_entropy``

All curvature estimators except ``histogram`` add a small jitter that breaks ties (see below).

The estimators are not interchangeable:
  - An entropy series is comparable only to another one computed with the same estimator (and order
    and k), so record the estimator with every result.
  - ``compute_entropy`` and ``vec_entropy`` use ``DEFAULT_ENTROPY_METHOD`` unless told otherwise.
  - ``renyi`` and ``tsallis`` (order 2) weigh the bulk of the distribution more than the Shannon-type
    estimators do. ``von_neumann`` measures the structure of the network, so its values are on
    another scale.
  - The KDE estimators (``kde_plugin``, ``kde_renyi``, ``kde_tsallis``) have a small downward bias for
    few edges, and a constant distribution gives a small negative value. Record the number of edges
    with the result.
"""

# %% Import
from __future__ import annotations

import warnings
import zlib
from typing import TYPE_CHECKING

from KDEpy import TreeKDE
from scipy.stats import differential_entropy

from hyphi._optional import needs_extra
from hyphi.modeling.graph_curvatures import extract_curvatures
from hyphi.spectral.laplace import laplace

if TYPE_CHECKING:
    from collections.abc import Callable

    import networkx as nx
    import numpy.typing as npt

import numpy as np

# %% Input without an entropy, and ties >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o

# Forman-Ricci curvature takes integer values on unweighted graphs, but the estimators assume continuous
# data: with ties the spacing estimators return -inf, the kNN distances are zero and the KDE bandwidth
# selection fails. Uniform jitter of half the smallest gap between distinct values breaks the ties. For
# curvature in steps of 1 this is U(-1/2, 1/2), and the Shannon-type estimators then give the discrete
# Shannon entropy of the values: about 0 for a constant distribution, more for a wider one. For continuous
# data the gap, and with it the jitter, is tiny. The jitter is seeded from the data.
#
# Limits of the jitter:
# (1) The kNN Renyi and Tsallis estimators give the entropy of order 2, not the Shannon entropy.
# (2) Steps other than 1 shift the estimate by about log(step). Unweighted Forman-Ricci curvature has
#     steps of 1.
# (3) The jitter width is half the smallest gap between distinct values. Exact ties next to unevenly
#     spaced values (integer curvature plus one value 1e-6 away, or Ollivier-Ricci curvature with many
#     edges at one constant) give all values that tiny width, and the differential estimators then read
#     far too low; use ``histogram`` for such data.
# (4) The jitter is drawn in edge order, so on tied data the estimate depends on how the nodes are
#     labelled.
#
# Entropies computed before the jitter was added can differ (issue #11).

# Returned for too few or non-finite curvature values. A constant distribution gives about 0 as well.
_CONTENTLESS_ENTROPY = 0.0

# Default neighbour count of the kNN estimators (kozachenko, renyi, tsallis), which need at least k + 1
# samples.
_DEFAULT_KNN_K = 4
_MIN_SAMPLES = _DEFAULT_KNN_K + 1

# A gap needs at least this many distinct values.
_MIN_DISTINCT = 2

# Gap of a constant distribution: 1.0, the step of integer Forman-Ricci curvature.
_DEFAULT_GAP = 1.0

# Decimals to which curvature values are rounded before the dither picks its seed and gap. Values
# that differ only in the last floating-point digits (about 1e-13 for Forman curvatures of a few
# hundred, for example after a uniform gain on the weights) then get the same jitter, so the entropy
# does not depend on them, unless such a difference moves a value across a rounding step (see
# ``_dither``); values closer than 1e-9 count as ties, far below any curvature spacing that carries
# meaning.
_SEED_DECIMALS = 9

# Tolerance for treating a Renyi/Tsallis order as the Shannon limit (order == 1).
_ORDER_TOL = 1e-9


def _dither(curvatures: npt.ArrayLike) -> np.ndarray:
    """
    Break ties in a discrete curvature distribution with uniform half-gap jitter.

    Adds ``U(-gap/2, +gap/2)`` noise, where ``gap`` is the smallest nonzero spacing between distinct
    curvature values (``_DEFAULT_GAP`` when the distribution is constant). The jitter is seeded from
    the data so the result is reproducible. Since 2.3.0 the values are first rounded to
    ``_SEED_DECIMALS`` decimals, and seed, gap and jitter all apply to the rounded values (before,
    the seed came from the exact bytes). Last-digit rounding differences, such as those a uniform
    gain leaves in gain-invariant curvatures, then give identical dithered values, so every
    estimator returns the same entropy, unless the difference moves a value across a step of the
    ninth decimal: the jitter is then drawn anew and the entropy agrees to about ``1e-4`` (see
    ``docs/gain-invariance.md``). The rounding moves a value by at most ``5e-10``. For
    unit-spaced integer curvature this is the standard quantization dither (recovering the discrete
    Shannon entropy); for continuous data the jitter is negligible.

    Parameters
    ----------
    curvatures : array-like
        Curvature values extracted from a graph (assumed to have at least two samples).

    Returns
    -------
    np.ndarray
        The dithered curvature values.

    """
    arr = np.asarray(curvatures, dtype=float)
    key = np.round(arr, _SEED_DECIMALS) + 0.0  # + 0.0 maps -0.0 to 0.0, which has other bytes
    uniq = np.unique(key)
    gap = float(np.min(np.diff(uniq))) if uniq.size >= _MIN_DISTINCT else _DEFAULT_GAP
    rng = np.random.default_rng(zlib.crc32(np.ascontiguousarray(key).tobytes()))
    return key + rng.uniform(-0.5 * gap, 0.5 * gap, size=arr.shape)


def _entropy_guard(curvatures: npt.ArrayLike, stacklevel: int = 4) -> float | None:
    """
    Return 0.0 for input that has no entropy, or None when there is a distribution to estimate.

    That is the case for fewer than ``_MIN_SAMPLES`` values and for values that are not finite. A constant
    distribution goes to the estimators: with the jitter its entropy is about 0.

    Parameters
    ----------
    curvatures : array-like
        The curvature values extracted from a graph.
    stacklevel : int
        ``stacklevel`` of the warning for non-finite values, set so that the warning names the line
        that called the estimator: 4 (the default) for an estimator that comes here through
        :func:`_prepare_curvatures`, 3 for one that calls this function directly.

    Returns
    -------
    float or None
        ``_CONTENTLESS_ENTROPY`` or None.

    """
    arr = np.asarray(curvatures, dtype=float)
    n_bad = int(arr.size - np.isfinite(arr).sum())
    if n_bad:
        # An ordered window reads about 0 too, hence the warning.
        warnings.warn(
            f"{n_bad} of {arr.size} curvature values are NaN or infinite (usually a NaN or infinite edge "
            f"weight upstream); the entropy is returned as {_CONTENTLESS_ENTROPY}, which is not an estimate.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
        return _CONTENTLESS_ENTROPY
    if arr.size < _MIN_SAMPLES:
        return _CONTENTLESS_ENTROPY
    return None


def _prepare_curvatures(curvatures: npt.ArrayLike) -> tuple[float | None, np.ndarray | None]:
    """
    Check the values and break their ties.

    Returns ``(0.0, None)`` for input without an entropy (see :func:`_entropy_guard`), else
    ``(None, values)``.
    """
    sentinel = _entropy_guard(curvatures)
    if sentinel is not None:
        return sentinel, None
    return None, _dither(curvatures)


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


# ---------------------
# Spacing-based Entropy Estimators
# ---------------------


def entropy_vasicek(
    G: nx.classes.graph.Graph, curvature: str = "formanCurvature", window_length: int | None = None
) -> float | np.floating:
    """
    Vasicek entropy estimator on graph curvatures.

    Parameters
    ----------
    G : nx.Graph
        Graph with curvature edge attributes.
    curvature : str
        Name of the curvature edge attribute.
    window_length : int or None
        Window length for Vasicek estimator.

    Returns
    -------
    float
        Vasicek entropy estimate, or 0.0 (see ``_entropy_guard``).

    """
    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    kwargs: dict = {"method": "vasicek", "nan_policy": "omit"}
    if window_length is not None:
        kwargs["window_length"] = window_length
    return differential_entropy(curvatures, **kwargs)


def entropy_van_es(G: nx.classes.graph.Graph, curvature: str = "formanCurvature") -> float | np.floating:
    """Van Es entropy estimator on graph curvatures."""
    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    return differential_entropy(curvatures, method="van es", nan_policy="omit")


def entropy_ebrahimi(G: nx.classes.graph.Graph, curvature: str = "formanCurvature") -> float | np.floating:
    """Ebrahimi entropy estimator on graph curvatures."""
    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    return differential_entropy(curvatures, method="ebrahimi", nan_policy="omit")


def entropy_correa(G: nx.classes.graph.Graph, curvature: str = "formanCurvature") -> float | np.floating:
    """Correa entropy estimator on graph curvatures."""
    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    return differential_entropy(curvatures, method="correa", nan_policy="omit")


# ---------------------
# KDE Plugin Entropy
# ---------------------


def entropy_kde_plugin(
    G: nx.classes.graph.Graph,
    curvature: str = "formanCurvature",
    kernel_type: str = "gaussian",
    bw: str | float | int = "ISJ",
    norm: int = 2,
) -> float:
    """
    Plugin entropy estimate using TreeKDE.

    Parameters
    ----------
    G : nx.Graph
        Graph with curvature edge attributes.
    curvature : str
        Name of the curvature edge attribute.
    kernel_type : str
        KDE kernel type.
    bw : str or float
        Bandwidth parameter.
    norm : int
        Norm for TreeKDE.

    Returns
    -------
    float
        Plugin entropy estimate ``-E[log f(X)]``, or 0.0 (see ``_entropy_guard``).

    """
    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    try:
        fvals = TreeKDE(kernel=kernel_type, bw=bw, norm=norm).fit(curvatures).evaluate(curvatures)
    except ValueError:
        # The bandwidth selection (e.g. ISJ) and evaluate() can fail on a narrow distribution. Use the
        # rule of Silverman then.
        fvals = TreeKDE(kernel=kernel_type, bw="silverman", norm=norm).fit(curvatures).evaluate(curvatures)
    epsilon = 1e-10
    log_fvals = np.log(fvals + epsilon)
    return -np.mean(log_fvals)


# ---------------------
# kNN-based Entropy Estimators
# ---------------------


def entropy_kozachenko(G: nx.classes.graph.Graph, curvature: str = "formanCurvature", k: int = 4) -> float:
    """Kozachenko-Leonenko kNN entropy estimator."""
    import infomeasure as im  # noqa: PLC0415 - lazy: keep infomeasure's import time out of `import hyphi`

    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    # infomeasure adds its own unseeded 1e-10 noise by default, which made the value differ from run
    # to run; _dither has already broken the ties, so switch it off (since 2.3.0).
    return im.entropy(curvatures, approach="metric", k=k, noise_level=0)


def entropy_renyi(
    G: nx.classes.graph.Graph, curvature: str = "formanCurvature", order: float | int = 2, k: int = 4
) -> float:
    """Rényi entropy estimator via kNN."""
    import infomeasure as im  # noqa: PLC0415 - lazy: keep infomeasure's import time out of `import hyphi`

    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    return im.entropy(curvatures, approach="renyi", alpha=order, k=k)


def entropy_tsallis(
    G: nx.classes.graph.Graph, curvature: str = "formanCurvature", order: float | int = 2, k: int = 4
) -> float:
    """Tsallis entropy estimator via kNN."""
    import infomeasure as im  # noqa: PLC0415 - lazy: keep infomeasure's import time out of `import hyphi`

    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    return im.entropy(curvatures, approach="tsallis", q=order, k=k)


# ---------------------
# Spectral (graph) Entropy
# ---------------------


def entropy_von_neumann(G: nx.classes.graph.Graph) -> float:
    """
    Von Neumann (spectral) graph entropy of the Laplacian divided by its trace.

    This is the entropy of the graph and not of its curvatures: of the eigenvalues of
    ``rho = L / tr(L)``, where ``L`` is the combinatorial Laplacian with the edge weights, if present. For
    the complete graph ``K_n`` it equals ``log(n - 1)``.

    It does not grow steadily with disorder: in a Watts-Strogatz sweep it peaks in the small-world
    regime, and a random graph can have a lower value than the lattice. Self-loops have no effect. The
    edge weights must not be negative.

    Parameters
    ----------
    G : nx.Graph
        Graph; edge weights are used if present.

    Returns
    -------
    float
        ``-sum_i lambda_i log lambda_i`` over the eigenvalues of ``L / tr(L)``, or 0.0 for a graph
        without edges.

    """
    import networkx as nx  # noqa: PLC0415 - local: top-level networkx is TYPE_CHECKING-only; this is the sole runtime use

    if G.number_of_edges() == 0:
        return _CONTENTLESS_ENTROPY
    adjacency = nx.to_numpy_array(G, weight="weight")
    eigenvalues, _, _ = laplace(adjacency)
    total = float(eigenvalues.sum())
    if total <= 0:
        return _CONTENTLESS_ENTROPY
    probs = np.clip(eigenvalues / total, 0.0, None)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


# ---------------------
# Histogram Entropy
# ---------------------


def entropy_histogram(
    G: nx.classes.graph.Graph, curvature: str = "formanCurvature", bins: str | int = "auto"
) -> float:
    """
    Binned Shannon entropy of the curvature distribution with Miller-Madow bias correction.

    Needs no jitter. The Miller-Madow term ``(K - 1) / (2 N)`` corrects the downward bias of the plugin
    Shannon entropy (``K`` = occupied bins, ``N`` = sample count).

    With the default ``bins="auto"`` and integer curvature every integer has a bin of its own, so a
    uniform distribution over ``k`` integers gives about ``log k``. For other data, or explicit ``bins``,
    the bins are those of ``numpy.histogram``.

    Parameters
    ----------
    G : nx.Graph
        Graph with curvature edge attributes.
    curvature : str
        Name of the curvature edge attribute.
    bins : str or int
        Bin specification (default ``"auto"``); see above for the integer-curvature handling.

    Returns
    -------
    float
        Bias-corrected discrete Shannon entropy in nats, or 0.0 (see ``_entropy_guard``).

    """
    curvatures = extract_curvatures(G, curvature=curvature)
    sentinel = _entropy_guard(curvatures, stacklevel=3)
    if sentinel is not None:
        return sentinel
    arr = np.asarray(curvatures, dtype=float)
    if bins == "auto" and np.allclose(arr, np.round(arr)):
        # One bin per integer.
        bins = np.arange(np.floor(arr.min()) - 0.5, np.ceil(arr.max()) + 1.5, 1.0)
    counts, _ = np.histogram(arr, bins=bins)
    counts = counts[counts > 0]
    n_samples = int(counts.sum())
    probs = counts / n_samples
    shannon = float(-np.sum(probs * np.log(probs)))
    miller_madow = (counts.size - 1) / (2 * n_samples)
    return shannon + miller_madow


# ---------------------
# KDE-plugin Renyi / Tsallis
# ---------------------


def _kde_density_at_samples(curvatures: np.ndarray, kernel_type: str, bw: str | float | int, norm: int) -> np.ndarray:
    """
    Fit a TreeKDE to the (dithered) curvatures and evaluate it at the sample points.

    Uses the rule of Silverman when the chosen bandwidth selection (e.g. ISJ) fails.
    """
    try:
        return TreeKDE(kernel=kernel_type, bw=bw, norm=norm).fit(curvatures).evaluate(curvatures)
    except ValueError:
        return TreeKDE(kernel=kernel_type, bw="silverman", norm=norm).fit(curvatures).evaluate(curvatures)


def entropy_kde_renyi(
    G: nx.classes.graph.Graph,
    curvature: str = "formanCurvature",
    order: float | int = 2,
    kernel_type: str = "gaussian",
    bw: str | float | int = "ISJ",
    norm: int = 2,
) -> float:
    """
    KDE-plugin Renyi entropy of order ``order`` on graph curvatures.

    The continuous-density companion of the kNN ``entropy_renyi``:
    ``H_a = 1/(1 - a) * log E_f[f^(a - 1)]``, estimated from a kernel density. At ``order == 1`` it
    reduces to the Shannon plugin (``entropy_kde_plugin``).

    Returns
    -------
    float
        Renyi-``order`` entropy estimate, or 0.0 (see ``_entropy_guard``).

    """
    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    # _prepare_curvatures returns (None, array) here, which ty cannot infer.
    fvals = _kde_density_at_samples(curvatures, kernel_type, bw, norm) + 1e-10  # ty: ignore[invalid-argument-type]
    if abs(order - 1.0) < _ORDER_TOL:
        return float(-np.mean(np.log(fvals)))
    integral = float(np.mean(fvals ** (order - 1)))  # E_f[f^(a-1)] = int f^a dx
    return float(np.log(integral) / (1.0 - order))


def entropy_kde_tsallis(
    G: nx.classes.graph.Graph,
    curvature: str = "formanCurvature",
    order: float | int = 2,
    kernel_type: str = "gaussian",
    bw: str | float | int = "ISJ",
    norm: int = 2,
) -> float:
    """
    KDE-plugin Tsallis entropy of order ``order`` on graph curvatures.

    The continuous-density companion of the kNN ``entropy_tsallis``:
    ``H_q = (1 - E_f[f^(q - 1)]) / (q - 1)``. At ``order == 1`` it reduces to the Shannon plugin.

    Returns
    -------
    float
        Tsallis-``order`` entropy estimate, or 0.0 (see ``_entropy_guard``).

    """
    sentinel, curvatures = _prepare_curvatures(extract_curvatures(G, curvature=curvature))
    if sentinel is not None:
        return sentinel
    # _prepare_curvatures returns (None, array) here, which ty cannot infer.
    fvals = _kde_density_at_samples(curvatures, kernel_type, bw, norm) + 1e-10  # ty: ignore[invalid-argument-type]
    if abs(order - 1.0) < _ORDER_TOL:
        return float(-np.mean(np.log(fvals)))
    integral = float(np.mean(fvals ** (order - 1)))
    return float((1.0 - integral) / (order - 1.0))


# ---------------------
# Estimator registry
# ---------------------

# The estimators by name. "kde" is an older name of "kde_plugin".
ESTIMATORS: dict[str, Callable] = {
    "vasicek": entropy_vasicek,
    "van_es": entropy_van_es,
    "ebrahimi": entropy_ebrahimi,
    "correa": entropy_correa,
    "kde_plugin": entropy_kde_plugin,
    "kde": entropy_kde_plugin,
    "kozachenko": entropy_kozachenko,
    "renyi": entropy_renyi,
    "tsallis": entropy_tsallis,
    "von_neumann": entropy_von_neumann,
    "histogram": entropy_histogram,
    "kde_renyi": entropy_kde_renyi,
    "kde_tsallis": entropy_kde_tsallis,
}

# The default estimator of compute_entropy and vec_entropy.
DEFAULT_ENTROPY_METHOD = "kozachenko"


def get_estimator(method: str) -> Callable:
    """
    Resolve an entropy estimator by name.

    Parameters
    ----------
    method : str
        One of the keys of ``ESTIMATORS``.

    Returns
    -------
    callable
        The estimator function.

    Raises
    ------
    ValueError
        If ``method`` is not a registered estimator name.

    """
    try:
        return ESTIMATORS[method]
    except KeyError:
        valid = ", ".join(sorted(ESTIMATORS))
        msg = f"Unknown entropy method {method!r}; choose from: {valid}"
        raise ValueError(msg) from None


# ---------------------
# Vectorised Helpers
# ---------------------


def vec_entropy(
    graphs: npt.NDArray[np.object_] | list[nx.classes.graph.Graph],
    estimator: Callable | None = None,
    parallel: bool = False,
) -> npt.NDArray[np.float64]:
    """
    Compute entropy over a list of curvature-annotated graphs.

    Parameters
    ----------
    graphs : list[nx.Graph]
        Graphs with curvature edge attributes.
    estimator : callable, optional
        Entropy estimator function taking a graph. Defaults to the registry's
        ``DEFAULT_ENTROPY_METHOD``.
    parallel : bool
        If True, use Ray for parallel computation.

    Returns
    -------
    np.ndarray
        Array of entropy values.

    """
    if estimator is None:
        estimator = ESTIMATORS[DEFAULT_ENTROPY_METHOD]

    if parallel:
        with needs_extra("parallel"):
            import ray  # noqa: PLC0415 - lazy: imported only on the parallel path

        @ray.remote
        def _par_estim(g):
            return estimator(g)

        h_refs = [_par_estim.remote(G) for G in graphs]
        h_map = ray.get(h_refs)
        ray.shutdown()
        return np.array(list(h_map))

    return np.array([estimator(G) for G in graphs])


def get_quantiles(
    G: nx.classes.graph.Graph, qs: npt.NDArray[np.float64] | list[float], curvature: str = "formanCurvature"
) -> npt.NDArray[np.float64]:
    """Get quantiles of the curvature distribution on a single graph.

    Returns NaN in the shape of ``qs`` for a graph without edges.
    """
    curvatures = extract_curvatures(G, curvature=curvature)
    if np.asarray(curvatures).size == 0:
        return np.full(np.shape(qs), np.nan, dtype=float)
    return np.quantile(curvatures, qs)


def vec_quantiles(
    graphs: npt.NDArray[np.object_] | list[nx.classes.graph.Graph],
    qs: npt.NDArray[np.float64] | list[float],
    curvature: str = "formanCurvature",
) -> npt.NDArray[np.float64]:
    """Get quantiles for a list of graphs."""
    return np.array([get_quantiles(G, qs=qs, curvature=curvature) for G in graphs])


# ---------------------
# Trace-complexity markers (second-order, on the entropy-over-time series H(t))
# ---------------------
#
# These functions take the entropy series that vec_entropy returns and measure its complexity.


def permutation_entropy(series: npt.ArrayLike, order: int = 3) -> float:
    """
    Permutation entropy of a 1-D series: the Shannon entropy of its ordinal-pattern distribution.

    A monotone series has a single ordinal pattern (entropy 0); an i.i.d. series approaches
    ``log(order!)``.

    Parameters
    ----------
    series : array-like
        1-D time series (e.g. the windowed entropy trace).
    order : int
        Embedding dimension (ordinal-pattern length), ``>= 2``.

    Returns
    -------
    float
        Permutation entropy in nats, or 0.0 if the series is too short.

    """
    arr = np.asarray(series, dtype=float).ravel()
    n_patterns = arr.size - order + 1
    if order < _MIN_DISTINCT or n_patterns < 1:
        return 0.0
    pattern_counts: dict[tuple[int, ...], int] = {}
    for i in range(n_patterns):
        key = tuple(int(j) for j in np.argsort(arr[i : i + order], kind="stable"))
        pattern_counts[key] = pattern_counts.get(key, 0) + 1
    counts = np.array(list(pattern_counts.values()), dtype=float)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log(probs)))


def sample_entropy(series: npt.ArrayLike, m: int = 2, r: float | None = None) -> float:
    """
    Sample entropy of a 1-D series: the negative log conditional probability of staying alike.

    ``-log(A / B)``: two subsequences alike for ``m`` points stay alike at the next point
    (self-matches excluded). Low for regular or periodic series, higher for irregular ones.

    Parameters
    ----------
    series : array-like
        1-D time series.
    m : int
        Embedding length.
    r : float, optional
        Chebyshev-distance tolerance; defaults to ``0.2 * std(series)``.

    Returns
    -------
    float
        Sample entropy in nats, or 0.0 if undefined (series too short, or no matches).

    """
    arr = np.asarray(series, dtype=float).ravel()
    n = arr.size
    if n < m + 2:
        return 0.0
    tol = 0.2 * float(np.std(arr)) if r is None else float(r)
    if tol <= 0:
        return 0.0

    def _count_matches(length: int) -> int:
        templates = np.array([arr[i : i + length] for i in range(n - length + 1)])
        total = 0
        for i in range(len(templates)):
            dist = np.max(np.abs(templates - templates[i]), axis=1)
            total += int(np.sum(dist <= tol) - 1)  # exclude the self-match
        return total

    b = _count_matches(m)
    a = _count_matches(m + 1)
    if b == 0 or a == 0:
        return 0.0
    return float(-np.log(a / b))


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
