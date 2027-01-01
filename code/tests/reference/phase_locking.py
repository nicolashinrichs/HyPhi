"""
Phase-locking value between phase series, from its defining sum.

Sources
-------
- Lachaux, J.-P., Rodriguez, E., Martinerie, J. and Varela, F. J. (1999). Measuring phase synchrony
  in brain signals. Human Brain Mapping 8, 194-208.
"""

import cmath

import numpy as np
import numpy.typing as npt


def phase_locking_value(phases: npt.ArrayLike) -> np.ndarray:
    """
    Phase-locking value of every pair of phase series.

    ``PLV(a, b) = | (1 / T) * sum_{t=1}^{T} exp(i (phi_a(t) - phi_b(t))) |`` (Lachaux et al. 1999).
    It is 1 for a phase difference that stays the same over the ``T`` samples and close to 0 for
    unrelated phases.

    Parameters
    ----------
    phases : array-like
        Phases in radians, one row per series and one column per sample.

    Returns
    -------
    np.ndarray
        Symmetric ``(n, n)`` array with ones on the diagonal.

    """
    phi = np.asarray(phases, dtype=float)
    n, samples = phi.shape
    locking = np.ones((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            total = sum(cmath.exp(1j * (float(phi[a, t]) - float(phi[b, t]))) for t in range(samples))
            locking[a, b] = locking[b, a] = abs(total) / samples
    return locking
