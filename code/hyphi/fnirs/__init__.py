"""
fNIRS hyperscanning: SNIRF input, conversion to haemoglobin, and windowed connectivity.

MNE reads the recording and converts it (optical density, modified Beer-Lambert law, TDDR motion
correction). HyPhi computes the connectivity of shape ``(windows, nodes, nodes)``. MNE is imported when
one of the input functions is called.
"""

# %% Imports
from .connectivity import windowed_correlation
from .io import haemoglobin_data, load_snirf, to_haemoglobin

__all__ = [
    "haemoglobin_data",
    "load_snirf",
    "to_haemoglobin",
    "windowed_correlation",
]
