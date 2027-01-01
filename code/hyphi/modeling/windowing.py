"""
Phase-locking values (PLV) and PLV graphs over sliding windows.

``compute_plv_pair`` takes two phase series and ``compute_plv_matrix`` all channels.
``get_plv_matrix`` in :mod:`hyphi.simulation.kuramoto_simulations` computes the same with JAX for simulated
phases; the two agree to float32 precision (``test_jax_plv_matches_numpy``).
"""

# %% Import
import networkx as nx
import numpy as np

__all__ = [
    "build_graphs_from_matrices",
    "compute_plv_matrix",
    "compute_plv_pair",
    "sliding_window_plv",
]

# Number of dimensions expected for a 2-D phase array.
_NDIM_2D = 2

# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def compute_plv_pair(phases_i: np.ndarray, phases_j: np.ndarray) -> float:
    """
    Phase-locking value (PLV) between two phase time series.

    ``PLV = |mean_t exp(i * (phi_i - phi_j))|``, as in :func:`compute_plv_matrix`.

    Parameters
    ----------
    phases_i, phases_j : np.ndarray
        Phase time series of shape ``(T,)`` in radians.

    Returns
    -------
    float
        PLV in [0, 1]; 1.0 means perfect phase locking.

    """
    phi_i = np.asarray(phases_i, dtype=float)
    phi_j = np.asarray(phases_j, dtype=float)
    return float(np.abs(np.mean(np.exp(1j * (phi_i - phi_j)))))


def compute_plv_matrix(phase_window):
    """
    Compute the PLV connectivity matrix for a single window.

    Parameters
    ----------
    phase_window : np.ndarray
        Phase time series of shape (N_oscillators, T_window).

    Returns
    -------
    np.ndarray
        Symmetric PLV matrix of shape (N, N) with values in [0, 1].

    """
    # Vectorised PLV: PLV_ij = |mean(exp(j * (phi_i - phi_j)))|
    # phase_window shape: (N, T)
    # Compute pairwise phase differences
    # exp_phases shape: (N, T)
    exp_phases = np.exp(1j * phase_window)

    # PLV matrix: (N, N) = |<exp(j*phi_i) * conj(exp(j*phi_j))>_t|
    #                     = |mean over t of exp(j*(phi_i - phi_j))|
    T = phase_window.shape[1]
    C = np.abs(exp_phases @ exp_phases.conj().T) / T

    # Ensure exact symmetry
    return (C + C.T) / 2.0


def sliding_window_plv(phases, win_size, win_stride, samples_axis=-1):
    """
    Build a time series of PLV graphs using a sliding window.

    Parameters
    ----------
    phases : np.ndarray
        2-D phase trajectories. By default the channels/oscillators are the first axis and
        time is the last axis, i.e. shape ``(N, T)``.
    win_size : int
        Number of time-steps per window.
    win_stride : int
        Stride between consecutive windows.
    samples_axis : int, default=-1
        Which axis is the time/samples axis. The default (``-1``) treats ``phases`` as
        ``(N, T)``; pass ``samples_axis=0`` for ``(T, N)`` input.

    Returns
    -------
    list[nx.Graph]
        List of weighted NetworkX graphs, one per window, without self-loops.

    """
    phases = np.asarray(phases)
    if phases.ndim != _NDIM_2D:
        raise ValueError(f"phases must be 2-D, got shape {phases.shape}")
    if win_size < 1:
        raise ValueError(f"win_size must be at least 1, got {win_size}.")
    if win_stride < 1:
        raise ValueError(f"win_stride must be at least 1, got {win_stride}.")

    # To (N, T).
    phases = np.moveaxis(phases, samples_axis, -1)

    _N, T = phases.shape
    graphs = []

    for start in range(0, T - win_size + 1, win_stride):
        window_phases = phases[:, start : start + win_size]
        graphs.append(_graph_from_matrix(compute_plv_matrix(window_phases)))

    return graphs


def build_graphs_from_matrices(matrices):
    """
    Convert a sequence of adjacency matrices to NetworkX graphs.

    Parameters
    ----------
    matrices : np.ndarray or list of np.ndarray
        Each element is a 2-D adjacency matrix.

    Returns
    -------
    list[nx.Graph]
        List of weighted NetworkX graphs, without self-loops (the diagonal is ignored).

    Notes
    -----
    The entries are used as they are, sign included. Where a matrix is not symmetric, the entry below
    the diagonal gives the weight of the pair, and the entry above it only where the one below is zero.
    :func:`hyphi.analyses.build_sliding_window_graphs` takes the absolute value, keeps a non-zero
    diagonal as self-loops and also accepts one 2-D matrix.

    """
    if isinstance(matrices, np.ndarray) and matrices.ndim == _NDIM_2D:
        raise ValueError(
            f"expected a sequence of 2-D matrices, got one array of shape {matrices.shape}; "
            "pass [matrix] for a single window."
        )
    return [_graph_from_matrix(mat) for mat in matrices]


def _graph_from_matrix(mat):
    """Weighted undirected graph from an adjacency matrix, without self-loops.

    A coupling matrix such as PLV has ones on its diagonal (each channel with itself). Kept as
    edges, they become self-loops that enter every node's degree and strength and so bias the
    curvature, so the diagonal is zeroed first.
    """
    a = np.array(mat, dtype=float)
    np.fill_diagonal(a, 0.0)
    return nx.from_numpy_array(a, create_using=nx.Graph)


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
