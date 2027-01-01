"""
From data preprocessed with HyPyP or MNE to phases and PLV graphs.

Takes an MNE ``Raw`` or ``Epochs``, an object with ``get_data`` or an array, and computes the instantaneous
phase from the analytic signal. Phase has a meaning for narrowband signals only, and this module does not
filter, so the input must be limited to one frequency band.
"""

# %% Import
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.signal import hilbert

from hyphi.modeling.windowing import sliding_window_plv

if TYPE_CHECKING:
    import networkx as nx

logger = logging.getLogger(__name__)

__all__ = [
    "epochs_to_phase",
    "epochs_to_plv_graphs",
]

# An MNE Epochs array is (n_epochs, n_channels, n_times); Raw and 2D inputs are (n_channels, n_times).
_EPOCHED_NDIM = 3
_CHANNELS_TIME_NDIM = 2


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def _to_data_array(inst: Any, picks: Any = None) -> np.ndarray:
    """Resolve an MNE/HyPyP object or an array to a NumPy data array."""
    if hasattr(inst, "get_data"):  # MNE Raw or Epochs, or a HyPyP object
        data = inst.get_data(picks=picks) if picks is not None else inst.get_data()
        return np.asarray(data)
    return np.asarray(inst)


def _instantaneous_phase(data_2d: np.ndarray) -> np.ndarray:
    """Instantaneous phase (radians) of a ``(n_channels, n_times)`` signal via the analytic signal."""
    return np.angle(hilbert(data_2d, axis=-1))


def epochs_to_phase(inst: Any, picks: Any = None) -> np.ndarray:
    """
    Extract the instantaneous phase of a band-limited signal as a ``(n_channels, n_times)`` array.

    The input must be limited to one frequency band. A wideband signal raises no error, but its phase has
    no meaning.

    Parameters
    ----------
    inst : mne.Epochs, mne.io.Raw, object with ``get_data``, or np.ndarray
        A preprocessed, band-limited signal. For epochs (3D) the phase is computed per epoch and then
        joined along time. A window across such a join mixes two epochs; ``epochs_to_plv_graphs`` keeps
        its windows within the epochs.
    picks : optional
        Channel selection, forwarded to ``get_data`` for MNE/HyPyP objects; ignored for arrays.

    Returns
    -------
    np.ndarray
        Instantaneous phase in radians, shape ``(n_channels, n_times)``, values in [-pi, pi].

    """
    data = _to_data_array(inst, picks=picks)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if data.ndim == _EPOCHED_NDIM:
        return np.concatenate([_instantaneous_phase(data[e]) for e in range(data.shape[0])], axis=-1)
    if data.ndim == _CHANNELS_TIME_NDIM:
        return _instantaneous_phase(data)
    msg = f"Expected 1D, 2D, or 3D data, got shape {data.shape}"
    raise ValueError(msg)


def epochs_to_plv_graphs(inst: Any, win_size: int, win_stride: int, picks: Any = None) -> list[nx.Graph]:
    """
    Compute sliding-window PLV graphs from a preprocessed signal.

    For epochs (3D) the windows lie within each epoch, and the graphs of all epochs form one series. The
    input must be limited to one frequency band (see ``epochs_to_phase``).

    Parameters
    ----------
    inst : mne.Epochs, mne.io.Raw, object with ``get_data``, or np.ndarray
        A preprocessed, band-limited signal.
    win_size : int
        Number of time steps per window.
    win_stride : int
        Stride between consecutive windows.
    picks : optional
        Channel selection forwarded to the adapter.

    Returns
    -------
    list[nx.Graph]
        One weighted PLV graph per window (per-epoch windows concatenated for an epoched input).

    """
    data = _to_data_array(inst, picks=picks)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    # With more channels than samples in a window the PLV is not reliable.
    if data.ndim >= _CHANNELS_TIME_NDIM and data.shape[-2] > data.shape[-1]:
        msg = (
            f"more channels ({data.shape[-2]}) than time samples ({data.shape[-1]}) per epoch/window; "
            "the PLV over so few samples is unreliable. Provide more time samples than channels."
        )
        raise ValueError(msg)
    if data.ndim == _CHANNELS_TIME_NDIM:
        return sliding_window_plv(_instantaneous_phase(data), win_size, win_stride)
    if data.ndim == _EPOCHED_NDIM:
        if win_size > data.shape[-1]:
            logger.warning(
                "epochs_to_plv_graphs: win_size=%d exceeds the epoch length %d, so no window fits "
                "within an epoch and no graphs are produced. Reduce win_size, or pass continuous "
                "(2-D) data if you intend to window across the recording.",
                win_size,
                data.shape[-1],
            )
        graphs: list[nx.Graph] = []
        for e in range(data.shape[0]):
            graphs.extend(sliding_window_plv(_instantaneous_phase(data[e]), win_size, win_stride))
        return graphs
    msg = f"Expected 1D, 2D, or 3D data, got shape {data.shape}"
    raise ValueError(msg)


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
