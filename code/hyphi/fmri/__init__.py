"""
fMRI hyperscanning: parcellation of NIfTI images and ROI connectivity.

nilearn reads, masks and parcellates the preprocessed image. HyPhi computes the connectivity of shape
``(windows, ROIs, ROIs)``. nilearn is optional and is imported when ``parcellate`` is called.
"""

# %% Imports
from .connectivity import roi_correlation, roi_partial_correlation
from .io import parcellate

__all__ = [
    "parcellate",
    "roi_correlation",
    "roi_partial_correlation",
]
