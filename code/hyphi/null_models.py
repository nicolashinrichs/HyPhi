"""
Null models for hyperscanning data.

Three families of controls:

1. Signals: phase randomization and circular time shift of each channel. Both keep the spectrum
   and the autocorrelation of every channel and remove the alignment between channels.
2. Dyads: exchange of the second subject between dyads, and shuffled dyad labels. They remove the
   real pairing and keep the structure within each brain.
3. Conditions: condition labels shuffled within each dyad, trial by trial, as in
   :func:`hyphi.stats.hierarchical_permutation_test`.

Every function takes a :class:`numpy.random.Generator`.

Years: 2026
"""

from __future__ import annotations

# %% Import
import logging

import networkx as nx
import numpy as np

# %% Set global vars & paths >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
logger = logging.getLogger(__name__)

# A derangement needs at least this many elements.
_MIN_FOR_DERANGEMENT = 2

__all__ = [
    "circular_time_shift",
    "condition_label_shuffle_within_dyad",
    "configuration_model_null",
    "degree_preserving_rewire",
    "dyad_label_shuffle",
    "dyad_subject_swap",
    "generate_surrogate_stack",
    "phase_randomize",
]

_VALID_METHODS = {"phase_randomize", "circular_time_shift", "dyad_subject_swap"}


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def _as_rng(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def _as_channels(signal: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return the signal as ``(n_channels, T)`` and whether it came in as ``(T,)``."""
    arr = np.asarray(signal)
    if arr.ndim not in (1, 2):
        raise ValueError(f"signal must have shape (T,) or (n_channels, T), got {arr.shape}.")
    return (arr[np.newaxis, :], True) if arr.ndim == 1 else (arr, False)


def _random_derangement(n: int, rng: np.random.Generator, max_tries: int = 100) -> np.ndarray:
    """
    Random derangement of ``[0, n)``, a permutation without fixed points.

    For ``n < 2`` no derangement exists, so the identity ``arange(n)`` is returned (``[]`` or ``[0]``).
    """
    if n < _MIN_FOR_DERANGEMENT:
        return np.arange(n)
    base = np.arange(n)
    for _ in range(max_tries):
        perm = rng.permutation(n)
        if not np.any(perm == base):
            return perm
    # No derangement was drawn. A rotation is one, but not a random one, hence the warning.
    logger.warning(
        "_random_derangement: no random derangement found in %d tries for n=%d; "
        "falling back to a deterministic rotation (surrogate not uniformly random).",
        max_tries,
        n,
    )
    return np.roll(base, 1)


# ---------------------
# Signal-level surrogates
# ---------------------


def phase_randomize(
    signal: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Phase-randomization surrogate, drawn for each channel on its own (Theiler et al., 1992).

    Randomises the Fourier phases of each channel independently and keeps its amplitude
    spectrum, hence its power spectrum and autocorrelation. The distribution of the sample
    values is not kept, and all cross-channel structure is lost, within one brain as well as
    between brains. The multivariate surrogate of Prichard and Theiler (1994), which adds the same
    phases to all channels and keeps their cross-correlations, is not implemented. A signal of
    fewer than three samples comes back unchanged.

    Parameters
    ----------
    signal : np.ndarray
        ``(T,)`` or ``(n_channels, T)``.
    rng : np.random.Generator, optional
        RNG.

    Returns
    -------
    np.ndarray
        Surrogate with the input's shape and power spectrum.

    References
    ----------
    Theiler, J., Eubank, S., Longtin, A., Galdrikian, B. and Farmer, J. D. (1992). Testing for
    nonlinearity in time series: the method of surrogate data. Physica D 58, 77-94.

    Prichard, D. and Theiler, J. (1994). Generating surrogate data for time series with several
    simultaneously measured variables. Physical Review Letters 73, 951.

    """
    rng = _as_rng(rng)
    arr, one_d = _as_channels(signal)
    n_channels, T = arr.shape

    out = np.empty_like(arr, dtype=float)
    for ch in range(n_channels):
        fft_vals = np.fft.rfft(arr[ch])
        amp = np.abs(fft_vals)
        random_phases = rng.uniform(0.0, 2 * np.pi, size=len(fft_vals))
        # The mean (and for even T the Nyquist) coefficient is real, and np.angle keeps its sign.
        random_phases[0] = np.angle(fft_vals[0])
        if T % 2 == 0:
            random_phases[-1] = np.angle(fft_vals[-1])
        out[ch] = np.fft.irfft(amp * np.exp(1j * random_phases), n=T)

    return out[0] if one_d else out


def circular_time_shift(
    signal: np.ndarray,
    min_shift: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Channel-wise circular time-shift surrogate.

    Each channel is rotated by a random offset in
    ``[min_shift, T - min_shift)``. This keeps the autocorrelation and the amplitude
    distribution of each channel and removes the alignment between channels.

    Parameters
    ----------
    signal : np.ndarray
        ``(T,)`` or ``(n_channels, T)``.
    min_shift : int
        Minimum absolute shift (avoids trivially small rotations).
    rng : np.random.Generator, optional
        RNG.

    Returns
    -------
    np.ndarray
        Shifted surrogate.

    """
    rng = _as_rng(rng)
    arr, one_d = _as_channels(signal)
    n_channels, T = arr.shape
    if 2 * min_shift >= T:
        raise ValueError(f"Signal length {T} too short for min_shift={min_shift}.")

    out = np.empty_like(arr)
    for ch in range(n_channels):
        shift = int(rng.integers(min_shift, T - min_shift))
        out[ch] = np.roll(arr[ch], shift)

    return out[0] if one_d else out


# ---------------------
# Dyad-level surrogates
# ---------------------


def dyad_subject_swap(
    data_matrix: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Make pseudo-dyads by exchanging subject B between dyads.

    Subject B of each dyad is replaced by subject B of another dyad, after a random derangement of the
    dyads, so no dyad keeps its pairing.

    Parameters
    ----------
    data_matrix : np.ndarray
        Shape ``(n_dyads, 2, T)`` or ``(n_dyads, 2, n_channels, T)``.  Axis 1
        indexes subject A (0) and subject B (1).
    rng : np.random.Generator, optional
        RNG.

    Returns
    -------
    np.ndarray
        Same shape as the input.

    """
    rng = _as_rng(rng)
    n_dyads = data_matrix.shape[0]
    if n_dyads < _MIN_FOR_DERANGEMENT:
        logger.warning("dyad_subject_swap: n_dyads=%d — nothing to swap.", n_dyads)
        return data_matrix.copy()

    perm = _random_derangement(n_dyads, rng)
    out = data_matrix.copy()
    out[:, 1] = data_matrix[perm, 1]
    return out


def dyad_label_shuffle(
    dyad_labels: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Shuffle dyad assignment across observations.

    The number of observations per dyad stays the same. A mixed-effects model with
    ``groups=shuffled_labels`` should give a group variance near zero.

    Parameters
    ----------
    dyad_labels : np.ndarray
        Shape ``(n_observations,)``.
    rng : np.random.Generator, optional
        RNG.

    Returns
    -------
    np.ndarray
        Shape ``(n_observations,)`` with labels permuted uniformly at random.

    """
    rng = _as_rng(rng)
    return rng.permutation(np.asarray(dyad_labels))


def condition_label_shuffle_within_dyad(
    condition_labels: np.ndarray,
    dyad_labels: np.ndarray,
    trial_labels: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Shuffle condition labels within each dyad.

    With ``trial_labels`` all rows of a trial keep one label, as in the permutation test of
    :mod:`hyphi.stats`. Otherwise the labels are permuted over all observations of each dyad.

    Parameters
    ----------
    condition_labels : np.ndarray
        Per-observation condition labels.
    dyad_labels : np.ndarray
        Per-observation dyad labels (same length).
    trial_labels : np.ndarray, optional
        Per-observation trial ids (same length). Use them for windowed data.
    rng : np.random.Generator, optional
        RNG.

    Returns
    -------
    np.ndarray
        Shuffled condition labels, same shape as input.

    """
    rng = _as_rng(rng)
    cond = np.asarray(condition_labels).copy()
    dyad = np.asarray(dyad_labels)

    if trial_labels is None:
        for d in np.unique(dyad):
            mask = dyad == d
            cond[mask] = rng.permutation(cond[mask])
        return cond

    trial = np.asarray(trial_labels)
    for d in np.unique(dyad):
        mask = dyad == d
        sub_trials = trial[mask]
        sub_cond = cond[mask]
        uniq_trials, first_idx = np.unique(sub_trials, return_index=True)
        trial_cond = sub_cond[first_idx]
        # Each block of dyad and trial must have one condition.
        for t in uniq_trials:
            if np.unique(sub_cond[sub_trials == t]).size > 1:
                msg = f"dyad {d} trial {t} has multiple conditions; each trial must carry exactly one."
                raise ValueError(msg)
        perm = rng.permutation(len(uniq_trials))
        mapping = dict(zip(uniq_trials, trial_cond[perm], strict=True))
        cond[mask] = np.array([mapping[t] for t in sub_trials])
    return cond


# ---------------------
# Convenience: generate a stack of surrogates
# ---------------------


def generate_surrogate_stack(
    data: np.ndarray,
    method: str = "phase_randomize",
    n_surrogates: int = 100,
    rng: np.random.Generator | None = None,
    **kwargs,
) -> np.ndarray:
    """
    Generate ``n_surrogates`` stacked copies of ``data`` under the requested null.

    Parameters
    ----------
    data : np.ndarray
        Input; the required shape depends on ``method``.
    method : {"phase_randomize", "circular_time_shift", "dyad_subject_swap"}
        Which signal/dyad-level surrogate to apply.
    n_surrogates : int
        Number of surrogates to generate.
    rng : np.random.Generator, optional
        RNG.
    **kwargs
        Forwarded to the underlying generator (e.g. ``min_shift``).

    Returns
    -------
    np.ndarray
        Stacked surrogates, shape ``(n_surrogates, *data.shape)``.

    """
    if method not in _VALID_METHODS:
        raise ValueError(f"method must be one of {sorted(_VALID_METHODS)}; got {method!r}")
    rng = _as_rng(rng)
    dispatch = {
        "phase_randomize": phase_randomize,
        "circular_time_shift": circular_time_shift,
        "dyad_subject_swap": dyad_subject_swap,
    }
    fn = dispatch[method]
    return np.stack([fn(data, rng=rng, **kwargs) for _ in range(n_surrogates)], axis=0)


# ---------------------
# Intra-brain (single-graph) surrogates
# ---------------------
# The network of one brain has no pairing to remove. These two functions keep the degree of every node
# and randomise which nodes are connected.

# A double-edge swap needs at least two edges to swap and four nodes to keep it simple.
_MIN_SWAP_EDGES = 2
_MIN_SWAP_NODES = 4


def degree_preserving_rewire(
    graph: nx.Graph,
    n_swaps: int | None = None,
    rng: np.random.Generator | None = None,
) -> nx.Graph:
    """
    Degree-preserving edge-rewiring surrogate of a single graph.

    Randomises the topology by repeated double-edge swaps, which keep every node's degree
    fixed. Operates on the connection structure (degree sequence) and does not handle edge
    weights: an edge that is never swapped keeps its weight, and a new edge has none (see
    :func:`hyphi.analyses.prune_graph_by_weight` for how the curvature functions read a missing
    weight). To compare curvatures, remove the weights from the rewired graph and from the
    original one. Returns a copy; the input graph is untouched.

    Needs an undirected simple graph (``nx.Graph``). A complete graph or a star has no other
    graph with the same degrees; the function then warns and returns a copy. The mean of 1d
    Forman-Ricci curvature depends on the degrees alone, so this null cannot test it; use a
    statistic of the distribution, for example its entropy.

    Parameters
    ----------
    graph : nx.Graph
        The single-brain connectivity graph (undirected, simple).
    n_swaps : int, optional
        Number of double-edge swaps to attempt. Defaults to ``10 * n_edges``.
    rng : np.random.Generator, optional
        RNG.

    Returns
    -------
    nx.Graph
        A degree-matched rewired copy.

    """
    if graph.is_directed() or graph.is_multigraph():
        raise TypeError("degree_preserving_rewire requires an undirected simple graph (nx.Graph).")
    rng = _as_rng(rng)
    rewired = graph.copy()
    n_edges = rewired.number_of_edges()
    if n_edges < _MIN_SWAP_EDGES or rewired.number_of_nodes() < _MIN_SWAP_NODES:
        # Too few edges or nodes for a swap.
        return rewired
    n_swaps = n_swaps if n_swaps is not None else 10 * n_edges
    seed = int(rng.integers(0, 2**32 - 1))
    original_edges = set(rewired.edges())
    try:
        nx.double_edge_swap(rewired, nswap=n_swaps, max_tries=n_swaps * 10, seed=seed)
    except nx.NetworkXAlgorithmError:
        # networkx raises this error when no swap exists (a complete graph or a star) or when max_tries
        # runs out. In the second case some edges have been swapped and the graph can be used.
        if set(rewired.edges()) == original_edges:
            logger.warning(
                "degree_preserving_rewire: no valid double-edge swap was found within the retry "
                "budget; the degree sequence may have a unique realisation (e.g. a complete or "
                "star graph) or the graph may be too small or dense to mix. Returning an unrewired "
                "copy; a permutation test against this null has no power.",
            )
        else:
            logger.warning(
                "degree_preserving_rewire: the swap budget (max_tries) was exhausted before "
                "completing the requested swaps; the returned graph is a valid degree-preserving "
                "null but is less thoroughly mixed than requested.",
            )
        return rewired
    if set(rewired.edges()) == original_edges:
        logger.warning(
            "degree_preserving_rewire: the rewired graph is identical to the input, so the "
            "null is degenerate (a permutation test against it has no power); the graph admits "
            "too few valid swaps to randomise.",
        )
    return rewired


def configuration_model_null(
    graph: nx.Graph,
    rng: np.random.Generator | None = None,
) -> nx.Graph:
    """
    Configuration-model surrogate of a single graph.

    Builds a new simple graph with approximately the same degree sequence as the input,
    randomising the edges. Self-loops and parallel edges from the multigraph construction are
    removed, so some degrees fall below those of the input; a near-complete graph can lose more
    than 30% of its edges. The nodes keep their names, the edge weights are not kept.

    Parameters
    ----------
    graph : nx.Graph
        The single-brain connectivity graph.
    rng : np.random.Generator, optional
        RNG.

    Returns
    -------
    nx.Graph
        A simple graph drawn from the configuration model of the degree sequence, on the same
        node set as the input.

    """
    rng = _as_rng(rng)
    nodes = list(graph.nodes())
    degree_sequence = [d for _, d in graph.degree()]
    seed = int(rng.integers(0, 2**32 - 1))
    multigraph = nx.configuration_model(degree_sequence, seed=seed)
    simple = nx.Graph(multigraph)  # collapse parallel edges
    simple.remove_edges_from(nx.selfloop_edges(simple))
    # configuration_model numbers the nodes; give them their names back.
    return nx.relabel_nodes(simple, dict(enumerate(nodes)))


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
