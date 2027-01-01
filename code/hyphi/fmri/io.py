"""
fMRI input: from a preprocessed NIfTI image to ROI time series.

HyPhi expects preprocessed images (fMRIPrep or similar) and lets nilearn read, mask and parcellate them.
The ROI time series of shape ``(n_rois, n_times)`` go to :mod:`hyphi.fmri.connectivity`. nilearn is an
optional dependency (``pip install 'hyphi[fmri]'``).
"""

# %% Import
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "parcellate",
]


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def parcellate(func_img: Any, atlas_img: Any, confounds: Any = None, **masker_kwargs: Any) -> np.ndarray:
    """
    Parcellate a preprocessed functional NIfTI into ROI time series.

    Wraps nilearn's ``NiftiLabelsMasker``: it applies the label atlas to the functional image,
    averages voxels within each ROI, and (optionally) regresses out confounds, returning one
    time series per ROI.

    Parameters
    ----------
    func_img : niimg-like
        A preprocessed 4D functional image (path or nibabel image).
    atlas_img : niimg-like
        A deterministic (label) atlas image, for example Schaefer or AAL.
    confounds : array-like or path, optional
        Confounds to regress out, forwarded to ``NiftiLabelsMasker.fit_transform``.
    **masker_kwargs
        Extra keyword arguments forwarded to ``NiftiLabelsMasker`` (for example
        ``standardize``, ``low_pass``, ``high_pass``, ``t_r``).

    Returns
    -------
    np.ndarray
        ROI time series of shape ``(n_rois, n_times)``.

    Raises
    ------
    ImportError
        If nilearn is not installed.

    """
    try:
        from nilearn.maskers import NiftiLabelsMasker  # noqa: PLC0415  # ty: ignore[unresolved-import]
    except ImportError as exc:  # pragma: no cover - exercised only without nilearn installed
        msg = "fMRI parcellation requires nilearn. Install the extra with: pip install 'hyphi[fmri]'"
        raise ImportError(msg) from exc

    masker = NiftiLabelsMasker(labels_img=atlas_img, **masker_kwargs)
    # nilearn returns (n_times, n_rois)
    roi_time_by_roi = masker.fit_transform(func_img, confounds=confounds)
    return np.asarray(roi_time_by_roi).T


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
