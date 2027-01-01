"""
Entropy estimators with a closed definition, written from the published formulas.

Every function takes the sample itself. The estimators of ``hyphi.modeling.entropies`` first break
ties with a small jitter, so a comparison must hand the same jittered sample to the function here.
All results are in nats.

Sources
-------
- Shannon, C. E. (1948). A mathematical theory of communication. Bell System Technical Journal 27,
  379-423.
- Abramowitz, M. and Stegun, I. A. (1964). Handbook of Mathematical Functions. National Bureau of
  Standards (formula 6.3.2 for the digamma function at an integer).
- Vasicek, O. (1976). A test for normality based on sample entropy. Journal of the Royal Statistical
  Society B 38, 54-59.
- van Es, B. (1992). Estimating functionals related to a density by a class of statistics based on
  spacings. Scandinavian Journal of Statistics 19, 61-72.
- Ebrahimi, N., Pflughoeft, K. and Soofi, E. S. (1994). Two measures of sample entropy. Statistics &
  Probability Letters 20, 225-234.
- Correa, J. C. (1995). A new estimator of entropy. Communications in Statistics - Theory and
  Methods 24, 2439-2449.
- Kozachenko, L. F. and Leonenko, N. N. (1987). Sample estimate of the entropy of a random vector.
  Problems of Information Transmission 23, 95-101.
- Kraskov, A., Stoegbauer, H. and Grassberger, P. (2004). Estimating mutual information. Physical
  Review E 69, 066138 (equation 20).
- Leonenko, N., Pronzato, L. and Savani, V. (2008). A class of Renyi information estimators for
  multidimensional densities. Annals of Statistics 36, 2153-2182 (equations 11, 12, 16, 17, 19
  and 20).
- Miller, G. A. (1955). Note on the bias of information estimates. In Information Theory in
  Psychology: Problems and Methods, 95-100.
- Rosenblatt, M. (1956). Remarks on some nonparametric estimates of a density function. Annals of
  Mathematical Statistics 27, 832-837.
- Parzen, E. (1962). On estimation of a probability density function and mode. Annals of
  Mathematical Statistics 33, 1065-1076.
- Ahmad, I. A. and Lin, P.-E. (1976). A nonparametric estimation of the entropy for absolutely
  continuous distributions. IEEE Transactions on Information Theory 22, 372-375.
- Renyi, A. (1961). On measures of entropy and information. Proceedings of the Fourth Berkeley
  Symposium on Mathematical Statistics and Probability 1, 547-561.
- Tsallis, C. (1988). Possible generalization of Boltzmann-Gibbs statistics. Journal of Statistical
  Physics 52, 479-487.
- Braunstein, S. L., Ghosh, S. and Severini, S. (2006). The Laplacian of a graph as a density
  matrix. Annals of Combinatorics 10, 291-317.
- Bandt, C. and Pompe, B. (2002). Permutation entropy: a natural complexity measure for time series.
  Physical Review Letters 88, 174102.
- Richman, J. S. and Moorman, J. R. (2000). Physiological time-series analysis using approximate
  entropy and sample entropy. American Journal of Physiology - Heart and Circulatory Physiology 278,
  H2039-H2049.
"""

import math

import numpy as np
import numpy.typing as npt

UNIT_BALL_VOLUME_1D = 2.0  # length of the interval [-1, 1]


def _order_statistics(sample: npt.ArrayLike) -> tuple[np.ndarray, int]:
    x = np.sort(np.asarray(sample, dtype=float).ravel())
    return x, x.size


def _padded(x: np.ndarray, index: int) -> float:
    """Order statistic ``X_(index)`` (counted from 1), with ``X_(i) = X_(1)`` below 1 and ``X_(n)`` above ``n``."""
    return float(x[min(max(index, 1), x.size) - 1])


def digamma_integer(n: int) -> float:
    """
    Digamma function at a positive integer.

    ``psi(n) = -gamma + sum_{j=1}^{n-1} 1 / j``, with Euler's constant ``gamma`` (Abramowitz and
    Stegun 1964, formula 6.3.2).
    """
    return -float(np.euler_gamma) + sum(1.0 / j for j in range(1, n))


def vasicek(sample: npt.ArrayLike, window: int) -> float:
    """
    Vasicek (1976) spacing estimate of the differential entropy.

    ``H = (1 / n) * sum_{i=1}^{n} log( n / (2 m) * (X_(i+m) - X_(i-m)) )`` with window ``m``, where
    ``X_(i) = X_(1)`` for ``i < 1`` and ``X_(i) = X_(n)`` for ``i > n``.
    """
    x, n = _order_statistics(sample)
    m = window
    return sum(math.log(n / (2 * m) * (_padded(x, i + m) - _padded(x, i - m))) for i in range(1, n + 1)) / n


def van_es(sample: npt.ArrayLike, window: int) -> float:
    """
    Van Es (1992) spacing estimate of the differential entropy.

    ``H = 1 / (n - m) * sum_{i=1}^{n-m} log( (n + 1) / m * (X_(i+m) - X_(i)) )
    + sum_{k=m}^{n} 1 / k + log(m) - log(n + 1)``.
    """
    x, n = _order_statistics(sample)
    m = window
    spacings = sum(math.log((n + 1) / m * (x[i + m - 1] - x[i - 1])) for i in range(1, n - m + 1)) / (n - m)
    return spacings + sum(1.0 / k for k in range(m, n + 1)) + math.log(m) - math.log(n + 1)


def ebrahimi(sample: npt.ArrayLike, window: int) -> float:
    """
    Ebrahimi, Pflughoeft and Soofi (1994) spacing estimate of the differential entropy.

    ``H = (1 / n) * sum_{i=1}^{n} log( n / (c_i m) * (X_(i+m) - X_(i-m)) )`` with
    ``c_i = 1 + (i - 1) / m`` for ``i <= m``, ``c_i = 2`` for ``m < i <= n - m`` and
    ``c_i = 1 + (n - i) / m`` for ``i > n - m``.
    """
    x, n = _order_statistics(sample)
    m = window
    total = 0.0
    for i in range(1, n + 1):
        if i <= m:
            c = 1 + (i - 1) / m
        elif i <= n - m:
            c = 2.0
        else:
            c = 1 + (n - i) / m
        total += math.log(n / (c * m) * (_padded(x, i + m) - _padded(x, i - m)))
    return total / n


def correa(sample: npt.ArrayLike, window: int) -> float:
    """
    Correa (1995) local-regression estimate of the differential entropy.

    ``H = -(1 / n) * sum_{i=1}^{n} log(b_i)`` with the local slope
    ``b_i = sum_j (X_(j) - Xbar_i) (j - i) / (n * sum_j (X_(j) - Xbar_i)^2)``, both sums over
    ``j = i - m, ..., i + m``, and ``Xbar_i`` the mean of those ``2 m + 1`` order statistics.
    """
    x, n = _order_statistics(sample)
    m = window
    total = 0.0
    for i in range(1, n + 1):
        local = [_padded(x, j) for j in range(i - m, i + m + 1)]
        mean = sum(local) / (2 * m + 1)
        numerator = sum((value - mean) * (j - i) for j, value in zip(range(i - m, i + m + 1), local, strict=True))
        denominator = n * sum((value - mean) ** 2 for value in local)
        total += math.log(numerator / denominator)
    return -total / n


def kth_neighbour_distances(sample: npt.ArrayLike, k: int) -> np.ndarray:
    """Distance from every point of a one-dimensional sample to its ``k``-th nearest other point."""
    x = np.asarray(sample, dtype=float).ravel()
    return np.array([sorted(abs(x[i] - x[j]) for j in range(x.size) if j != i)[k - 1] for i in range(x.size)])


def kozachenko_leonenko(sample: npt.ArrayLike, k: int = 4) -> float:
    """
    Kozachenko-Leonenko nearest-neighbour estimate of the differential entropy, in one dimension.

    ``H = psi(N) - psi(k) + (1 / N) * sum_i log(2 rho_i)``, with ``rho_i`` the distance from point
    ``i`` to its ``k``-th nearest neighbour and ``psi`` the digamma function (Kozachenko and
    Leonenko 1987, in the form of Kraskov et al. 2004, equation 20, where ``2 rho_i`` is the
    diameter of the interval around the point).
    """
    rho = kth_neighbour_distances(sample, k)
    return digamma_integer(rho.size) - digamma_integer(k) + float(np.mean(np.log(2.0 * rho)))


def knn_power_integral(sample: npt.ArrayLike, order: float, k: int = 4) -> float:
    """
    Nearest-neighbour estimate of ``I_q``, the integral of ``f^q``, for a one-dimensional sample.

    ``I = (1 / N) * sum_i zeta_i^(1 - q)`` with ``zeta_i = (N - 1) C_k V_1 rho_i``,
    ``C_k = (Gamma(k) / Gamma(k + 1 - q))^(1 / (1 - q))`` and ``V_1 = 2`` (Leonenko et al. 2008,
    equations 11 and 12). It is defined for ``q != 1`` and ``q < k + 1``.
    """
    rho = kth_neighbour_distances(sample, k)
    c_k = (math.gamma(k) / math.gamma(k + 1 - order)) ** (1.0 / (1.0 - order))
    zeta = (rho.size - 1) * c_k * UNIT_BALL_VOLUME_1D * rho
    return float(np.mean(zeta ** (1.0 - order)))


def knn_shannon_limit(sample: npt.ArrayLike, k: int = 4) -> float:
    """
    Limit of the nearest-neighbour Renyi and Tsallis estimates as the order tends to 1.

    ``H = (1 / N) * sum_i log(xi_i)`` with ``xi_i = (N - 1) exp(-psi(k)) V_1 rho_i`` (Leonenko et al.
    2008, equations 19 and 20). It differs from :func:`kozachenko_leonenko` by ``log(N - 1) - psi(N)``.
    """
    rho = kth_neighbour_distances(sample, k)
    return math.log(rho.size - 1) - digamma_integer(k) + float(np.mean(np.log(UNIT_BALL_VOLUME_1D * rho)))


def knn_renyi(sample: npt.ArrayLike, order: float = 2, k: int = 4) -> float:
    """Renyi entropy of order ``q``: ``log(I_q) / (1 - q)`` (Leonenko et al. 2008, equation 17); the limit at 1."""
    if order == 1:
        return knn_shannon_limit(sample, k)
    return math.log(knn_power_integral(sample, order, k)) / (1.0 - order)


def knn_tsallis(sample: npt.ArrayLike, order: float = 2, k: int = 4) -> float:
    """Tsallis entropy of order ``q``: ``(1 - I_q) / (q - 1)`` (Leonenko et al. 2008, equation 16); the limit at 1."""
    if order == 1:
        return knn_shannon_limit(sample, k)
    return (1.0 - knn_power_integral(sample, order, k)) / (order - 1.0)


def discrete_shannon(counts: npt.ArrayLike) -> float:
    """Shannon (1948) entropy of the relative frequencies of a table of counts: ``H = -sum_i p_i log(p_i)``."""
    occupied = [int(c) for c in np.asarray(counts).ravel() if c > 0]
    total = sum(occupied)
    return -sum(c / total * math.log(c / total) for c in occupied)


def miller_madow(counts: npt.ArrayLike) -> float:
    """
    Plug-in Shannon entropy of a table of counts with the Miller (1955) bias correction.

    ``H = -sum_i p_i log(p_i) + (K - 1) / (2 N)``, with ``p_i = n_i / N``, ``N`` the number of
    observations and ``K`` the number of non-empty cells.
    """
    occupied = [int(c) for c in np.asarray(counts).ravel() if c > 0]
    return discrete_shannon(occupied) + (len(occupied) - 1) / (2 * sum(occupied))


def gaussian_kde_at_sample(sample: npt.ArrayLike, bandwidth: float, drop_below: float = 0.0) -> np.ndarray:
    """
    Gaussian kernel density estimate evaluated at the sample points themselves.

    ``f(x_i) = (1 / n) * sum_j K_h(x_i - x_j)`` with ``K_h(d) = phi(d / h) / h``, ``phi`` the
    standard normal density and ``h`` the bandwidth (Rosenblatt 1956; Parzen 1962). The sum includes
    ``j = i``.

    A kernel value below ``drop_below`` is left out of the sum. The default keeps every term, which
    is the definition. A positive value gives a lower bound of the density, the bound that an
    evaluation with a truncated kernel cannot fall below.
    """
    x = np.asarray(sample, dtype=float).ravel()
    kernel = np.exp(-0.5 * ((x[:, None] - x[None, :]) / bandwidth) ** 2) / (bandwidth * math.sqrt(2.0 * math.pi))
    return np.where(kernel >= drop_below, kernel, 0.0).sum(axis=1) / x.size


def resubstitution_shannon(density: np.ndarray) -> float:
    """Resubstitution estimate of the Shannon entropy, ``-(1 / n) * sum_i log f(x_i)`` (Ahmad and Lin 1976)."""
    return -float(np.mean(np.log(density)))


def resubstitution_renyi(density: np.ndarray, order: float = 2) -> float:
    """
    Resubstitution estimate of the Renyi (1961) entropy ``log(int f^q) / (1 - q)``.

    The integral ``int f^q = E[f^(q-1)]`` is estimated by the mean of ``f(x_i)^(q-1)`` over the sample.
    """
    return math.log(float(np.mean(density ** (order - 1.0)))) / (1.0 - order)


def resubstitution_tsallis(density: np.ndarray, order: float = 2) -> float:
    """
    Resubstitution estimate of the Tsallis (1988) entropy ``(1 - int f^q) / (q - 1)``.

    The integral ``int f^q = E[f^(q-1)]`` is estimated by the mean of ``f(x_i)^(q-1)`` over the sample.
    """
    return (1.0 - float(np.mean(density ** (order - 1.0)))) / (order - 1.0)


def von_neumann(weights: np.ndarray) -> float:
    """
    Von Neumann entropy of a weighted graph.

    ``S = -sum_i lambda_i log(lambda_i)`` over the eigenvalues of the density matrix
    ``rho = L / tr(L)``, with ``L = D - A`` the combinatorial Laplacian (Braunstein et al. 2006).
    Zero eigenvalues contribute nothing.
    """
    a = np.asarray(weights, dtype=float)
    laplacian = np.diag(a.sum(axis=1)) - a
    eigenvalues = np.linalg.eigvalsh(laplacian / np.trace(laplacian))
    return -sum(float(lam) * math.log(lam) for lam in eigenvalues if lam > 0)


def permutation_entropy(series: npt.ArrayLike, order: int = 3) -> float:
    """
    Permutation entropy of a series (Bandt and Pompe 2002), with unit delay.

    Every run of ``order`` consecutive values is replaced by the permutation that sorts it, and the
    result is the Shannon entropy of the relative frequencies of those permutations.
    """
    x = [float(value) for value in np.asarray(series, dtype=float).ravel()]
    patterns: dict[tuple[int, ...], int] = {}
    for start in range(len(x) - order + 1):
        window = x[start : start + order]
        pattern = tuple(sorted(range(order), key=window.__getitem__))
        patterns[pattern] = patterns.get(pattern, 0) + 1
    return discrete_shannon(list(patterns.values()))


def sample_entropy(series: npt.ArrayLike, m: int = 2, r: float | None = None) -> float:
    """
    Sample entropy of a series (Richman and Moorman 2000).

    With ``N`` points, the templates ``x_m(i) = (u_i, ..., u_{i+m-1})`` and ``x_{m+1}(i)`` are formed
    for ``i = 1, ..., N - m`` only, so that both lengths use the same ``N - m`` starting points.
    ``B`` counts the ordered pairs ``i != j`` whose templates of length ``m`` lie within ``r`` of
    each other in the maximum norm, ``A`` counts the same for length ``m + 1``, and
    ``SampEn = -log(A / B)``. The tolerance defaults to 0.2 times the standard deviation.
    """
    u = np.asarray(series, dtype=float).ravel()
    n_templates = u.size - m
    tolerance = 0.2 * float(np.std(u)) if r is None else r

    def matches(length: int) -> int:
        templates = [u[i : i + length] for i in range(n_templates)]
        return sum(
            1
            for i in range(n_templates)
            for j in range(n_templates)
            if i != j and float(np.max(np.abs(templates[i] - templates[j]))) <= tolerance
        )

    return -math.log(matches(m + 1) / matches(m))
