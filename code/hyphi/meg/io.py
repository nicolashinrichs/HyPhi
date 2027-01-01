"""
MEG input with MNE.

Reads FIF recordings. :func:`hyphi.preprocessing.epochs_to_plv_graphs` turns them into graphs as it does
for EEG. To work with cortical sources, compute their time courses with the inverse operators of MNE and
use them like sensor channels.
"""

# %% Import
from __future__ import annotations

from typing import Any

from hyphi._optional import needs_extra

# mne takes seconds to import, so load_fif imports it when it is called.

__all__ = [
    "load_fif",
]


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def load_fif(path: Any, preload: bool = True) -> Any:
    """
    Read a FIF MEG recording into an MNE ``Raw`` object.

    Parameters
    ----------
    path : str or path-like
        Path to a ``.fif`` recording.
    preload : bool
        If True, load the data into memory.

    Returns
    -------
    mne.io.Raw
        The MEG recording. Band-limit it (filter to a narrow band) before extracting phase,
        since phase is only meaningful for a narrowband signal.

    """
    with needs_extra("eeg"):
        from mne.io import read_raw_fif  # noqa: PLC0415 (lazy: keep mne out of import hyphi)

    return read_raw_fif(path, preload=preload)


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
