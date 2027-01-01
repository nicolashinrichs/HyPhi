"""
Quantities that the surrogate generators of ``hyphi.null_models`` must preserve, from their definitions.

Sources
-------
- Theiler, J., Eubank, S., Longtin, A., Galdrikian, B. and Farmer, J. D. (1992). Testing for
  nonlinearity in time series: the method of surrogate data. Physica D 58, 77-94 (a surrogate with
  random Fourier phases keeps the amplitude of every Fourier coefficient).
- Wiener, N. (1930). Generalized harmonic analysis. Acta Mathematica 55, 117-258 (the
  autocorrelation and the power spectrum are a Fourier pair, so keeping one keeps the other).
- Lancaster, G., Iatsenko, D., Pidde, A., Ticcinelli, V. and Stefanovska, A. (2018). Surrogate data
  for hypothesis testing of physical systems. Physics Reports 748, 1-60 (rotation of a series).
- Stanley, R. P. (2012). Enumerative Combinatorics, volume 1, second edition. Cambridge University
  Press (derangements, section 2.2).
"""

import cmath
import math
from itertools import permutations

import numpy as np
import numpy.typing as npt


def amplitude_spectrum(signal: npt.ArrayLike) -> np.ndarray:
    """
    Amplitudes of the discrete Fourier transform of a real series, from the defining sum.

    ``|X_k|`` with ``X_k = sum_{t=0}^{T-1} x_t exp(-2 pi i k t / T)`` for ``k = 0, ..., floor(T / 2)``.
    A surrogate with random Fourier phases keeps every ``|X_k|`` (Theiler et al. 1992).
    """
    x = [float(value) for value in np.asarray(signal, dtype=float).ravel()]
    n = len(x)
    return np.array(
        [abs(sum(x[t] * cmath.exp(-2j * math.pi * k * t / n) for t in range(n))) for k in range(n // 2 + 1)]
    )


def circular_autocorrelation(signal: npt.ArrayLike) -> np.ndarray:
    """
    Circular autocorrelation of a series, from the defining sum.

    ``R(tau) = sum_{t=0}^{T-1} x_t x_{(t + tau) mod T}`` for ``tau = 0, ..., T - 1``. It is the
    Fourier partner of the power spectrum ``|X_k|^2`` (Wiener 1930) and is unchanged by a rotation
    of the series (Lancaster et al. 2018).
    """
    x = np.asarray(signal, dtype=float).ravel()
    n = x.size
    return np.array([sum(float(x[t] * x[(t + tau) % n]) for t in range(n)) for tau in range(n)])


def circular_shift_of(original: npt.ArrayLike, candidate: npt.ArrayLike) -> list[int]:
    """Return every ``s`` in ``0 .. T - 1`` for which ``candidate[t] == original[(t - s) mod T]`` for all ``t``."""
    a = np.asarray(original).ravel()
    b = np.asarray(candidate).ravel()
    return [s for s in range(a.size) if all(b[t] == a[(t - s) % a.size] for t in range(a.size))]


def is_derangement(permutation: npt.ArrayLike) -> bool:
    """Return True for a permutation of ``0 .. n - 1`` that leaves no element in place (Stanley 2012)."""
    p = [int(value) for value in np.asarray(permutation).ravel()]
    return sorted(p) == list(range(len(p))) and all(p[i] != i for i in range(len(p)))


def all_derangements(n: int) -> list[tuple[int, ...]]:
    """List every derangement of ``0 .. n - 1`` by checking each of the ``n!`` permutations."""
    return [p for p in permutations(range(n)) if all(p[i] != i for i in range(n))]


def count_derangements(n: int) -> int:
    """
    Count the derangements of ``n`` elements.

    Uses the recurrence ``D_n = (n - 1) (D_{n-1} + D_{n-2})`` with ``D_0 = 1`` and ``D_1 = 0``
    (Stanley 2012).
    """
    previous, current = 1, 0
    if n == 0:
        return previous
    for size in range(2, n + 1):
        previous, current = current, (size - 1) * (current + previous)
    return current
