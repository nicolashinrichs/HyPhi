"""
Inter-brain curvature under weak coupling: a two-brain simulator and a window-length calculator.

Two brains of ``n_regions`` regions each follow a factor model: ``n_modules`` modules with module
loadings U(0.4, 0.9), one global factor with loadings U(0, 0.5) and region noise variances
U(0.3, 0.8). Brain B is drawn with a different seed from brain A (two people, same module layout).
Each latent factor of A shares a component with its counterpart in B, so that the two correlate at
the coupling ``g``; the within-brain correlations do not depend on ``g``, and the population
inter-brain block is exactly ``g * K``. A window holds ``n`` independent Gaussian samples.

Graphs are proportionally thresholded at a fixed density (positive correlations only, raw ``r`` as
edge weight): the *bipartite* graph keeps the strongest inter-brain correlations only, the *joint*
graph the strongest of all pairs. Curvature is augmented Forman-Ricci curvature with triangles as
2-faces, either with area face weights ``(w_e w_ux w_vx)^(2/3)``, which make the curvature
invariant to a common gain on all weights, or with unit face weights.

Gain-noise identity. Proportional thresholding commutes with a common gain, and area-face
curvature ignores it, so a window's bipartite graph is ``g`` times that of ``K + E / g``, with
``E`` the estimation error: coupling reaches curvature only through noise enlarged by ``1 / g``,
to first order through ``g * sqrt(n)``. ``predicted_noise_share`` gives the expected share of kept
inter-brain edges that are absent from the noise-free graph (Fisher z, threshold treated as
deterministic), and ``required_window_length`` the smallest window whose predicted noise share
falls below a target, by default half of chance.

``simulate`` draws windows and returns, per window, the noise share and the correlation of the
kept edges' curvature with their noise-free values, for both graphs and both face weights.
"""

# %% Import
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from hyphi.backends.cpu_numpy import NumpyBackend
from hyphi.backends.graph_io import GraphArrays

__all__ = [
    "augmented_forman",
    "bipartite_threshold",
    "population_correlation",
    "predicted_noise_share",
    "proportional_threshold",
    "required_window_length",
    "simulate",
]

# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def _loadings(n_regions: int, n_modules: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Factor loadings (``n_regions`` x ``n_modules + 1``) and region noise variances of one brain."""
    rng = np.random.default_rng(seed)
    lo = np.zeros((n_regions, n_modules + 1))
    lo[np.arange(n_regions), np.repeat(np.arange(n_modules), n_regions // n_modules)] = rng.uniform(
        0.4, 0.9, n_regions
    )
    lo[:, n_modules] = rng.uniform(0.0, 0.5, n_regions)
    return lo, rng.uniform(0.3, 0.8, n_regions)


def population_correlation(
    g: float, n_regions: int = 40, n_modules: int = 4, seeds: tuple[int, int] = (1, 2)
) -> np.ndarray:
    """Joint population correlation of two brains whose corresponding latent factors correlate at ``g``."""
    la, ua = _loadings(n_regions, n_modules, seeds[0])
    lb, ub = _loadings(n_regions, n_modules, seeds[1])
    s = np.block([[la @ la.T + np.diag(ua), g * la @ lb.T], [g * lb @ la.T, lb @ lb.T + np.diag(ub)]])
    d = np.sqrt(np.diag(s))
    return s / np.outer(d, d)


def proportional_threshold(c: np.ndarray, density: float = 0.2) -> np.ndarray:
    """
    Keep the strongest positive correlations of all pairs up to ``density`` (joint graph).

    ``round(density * n_pairs)`` pairs are kept (a half rounds to the even number), at least one and at
    most the number of positive pairs. Which of several tied pairs is kept depends on the order of the
    nodes.
    """
    c = np.asarray(c, dtype=float)
    iu, ju = np.triu_indices(c.shape[0], 1)
    vals = np.where(c[iu, ju] > 0, c[iu, ju], 0.0)
    k = max(1, min(round(density * vals.size), int((vals > 0).sum())))
    keep = np.argpartition(-vals, k - 1)[:k]
    w = np.zeros_like(c)
    w[iu[keep], ju[keep]] = vals[keep]
    return w + w.T


def bipartite_threshold(c: np.ndarray, n_regions: int, density: float = 0.2) -> np.ndarray:
    """
    Keep the strongest positive inter-brain correlations only, up to ``density`` (bipartite graph).

    The count and the handling of ties follow :func:`proportional_threshold`, over the inter-brain
    pairs.
    """
    c = np.asarray(c, dtype=float)
    v = np.where(c[:n_regions, n_regions:] > 0, c[:n_regions, n_regions:], 0.0).ravel()
    k = max(1, min(round(density * v.size), int((v > 0).sum())))
    keep = np.argpartition(-v, k - 1)[:k]
    w = np.zeros((2 * n_regions, 2 * n_regions))
    w[keep // n_regions, n_regions + keep % n_regions] = v[keep]
    return w + w.T


def augmented_forman(w: np.ndarray, face_weight: str = "area") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Augmented Forman-Ricci curvature of every edge of a dense weight matrix, with unit node weights.

    ``face_weight="area"`` weights a triangle by ``(w_e w_ux w_vx)^(2/3)``, which makes the curvature
    invariant to a common gain on all weights; ``"unit"`` gives every triangle weight 1. Entries
    ``<= 0`` and the diagonal are not edges. This is the NumPy backend kernel
    (:func:`hyphi.backends.forman_curvature` with ``method="augmented"``) on the matrix's edges.

    Returns ``(ei, ej, curvature)`` in row-major upper-triangle edge order.
    """
    w = np.asarray(w, dtype=float)
    ei, ej = np.nonzero(np.triu(w, 1) > 0)
    graph = GraphArrays(n_nodes=w.shape[0], ei=ei, ej=ej, we=w[ei, ej], node_order=list(range(w.shape[0])))
    return ei, ej, NumpyBackend().forman_curvature(graph, method="augmented", face_weight=face_weight)


def _inter_pattern(w: np.ndarray, n_regions: int, face_weight: str) -> tuple[np.ndarray, np.ndarray]:
    """Kept inter-brain pairs (row-major over the A x B block) and their curvature (0 where no edge)."""
    iu = np.triu_indices(2 * n_regions, 1)
    inter = (iu[0] < n_regions) & (iu[1] >= n_regions)
    on = w[iu] > 0
    k = np.zeros(iu[0].size)
    k[on] = augmented_forman(w, face_weight)[2]
    return on[inter], k[inter]


_MIN_CORR_SAMPLES = 3


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < _MIN_CORR_SAMPLES or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def simulate(
    g: float,
    n: int,
    reps: int = 100,
    n_regions: int = 40,
    density: float = 0.2,
    seed: int = 20261204,
) -> dict[str, np.ndarray]:
    """
    Draw windows at coupling ``g`` and compare their graphs with the noise-free graphs.

    Each of the ``reps`` windows holds ``n`` samples.

    Returns arrays of length ``reps`` keyed ``"{graph}_{readout}"`` for graph in ``("bip", "joint")``:
    ``noise`` (share of kept inter-brain edges absent from the noise-free graph), ``fid_area`` and
    ``fid_unit`` (correlation of the kept edges' curvature with its noise-free value, area and unit
    faces), and ``mean_area`` (mean area-face curvature of the kept inter-brain edges).
    """
    s = population_correlation(g, n_regions)
    graphs = {
        "bip": lambda c: bipartite_threshold(c, n_regions, density),
        "joint": lambda c: proportional_threshold(c, density),
    }
    ref = {gr: {f: _inter_pattern(fn(s), n_regions, f) for f in ("area", "unit")} for gr, fn in graphs.items()}
    chol = np.linalg.cholesky(s)
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {}
    for _ in range(reps):
        r = np.corrcoef(chol @ rng.standard_normal((2 * n_regions, n)))
        for gr, fn in graphs.items():
            w = fn(r)
            for f in ("area", "unit"):
                on0, k0 = ref[gr][f]
                on, k = _inter_pattern(w, n_regions, f)
                both, m = on & on0, int(on.sum())
                if f == "area":
                    out.setdefault(f"{gr}_noise", []).append(float((on & ~on0).sum() / m) if m else np.nan)
                    out.setdefault(f"{gr}_mean_area", []).append(float(k[on].mean()) if m else np.nan)
                out.setdefault(f"{gr}_fid_{f}", []).append(_corr(k[both], k0[both]))
    return {key: np.asarray(v) for key, v in out.items()}


def predicted_noise_share(g: float, n: int, graph: str = "bip", n_regions: int = 40, density: float = 0.2) -> float:
    """
    Predict the share of kept inter-brain edges that are absent from the noise-free graph.

    For windows of ``n`` samples (Fisher z with standard error ``1 / sqrt(n - 3)``; the threshold
    is treated as fixed).
    """
    s = population_correlation(g, n_regions)
    iu = np.triu_indices(2 * n_regions, 1)
    if graph == "bip":
        rho = s[:n_regions, n_regions:].ravel()
        inter = np.ones(rho.size, bool)
        on0 = bipartite_threshold(s, n_regions, density)[:n_regions, n_regions:].ravel() > 0
    elif graph == "joint":
        rho = s[iu]
        inter = (iu[0] < n_regions) & (iu[1] >= n_regions)
        on0 = proportional_threshold(s, density)[iu] > 0
    else:
        raise ValueError(f"Unknown graph {graph!r}; expected 'bip' or 'joint'.")
    z, sd, k = np.arctanh(np.clip(rho, -0.999999, 0.999999)), 1.0 / np.sqrt(n - 3), round(density * rho.size)

    def p(t: float) -> np.ndarray:
        return norm.sf((np.arctanh(t) - z) / sd)

    q = p(brentq(lambda t: p(t).sum() - k, -0.999, 0.999))
    e = q[inter].sum()
    return float(q[inter & ~on0].sum() / e)


def required_window_length(
    g: float, target: float | None = None, n_regions: int = 40, density: float = 0.2, n_max: int = 100_000
) -> int:
    """
    Find the smallest window length at which the predicted noise share falls below ``target``.

    The length is in effective samples and refers to the bipartite graph; ``target`` defaults to
    half of chance, ``(1 - density) / 2``.
    """
    if g <= 0:
        raise ValueError("Without coupling (g <= 0) no window length suffices.")
    target = (1.0 - density) / 2.0 if target is None else target
    lo, hi = 4, 8
    while predicted_noise_share(g, hi, "bip", n_regions, density) > target:
        lo, hi = hi, hi * 2
        if hi > n_max:
            raise ValueError(f"No window length up to {n_max} reaches a noise share of {target}.")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if predicted_noise_share(g, mid, "bip", n_regions, density) > target:
            lo = mid
        else:
            hi = mid
    return hi
