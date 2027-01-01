"""
From data preprocessed with HyPyP or MNE to phases and PLV graphs.

HyPhi does no preprocessing of its own (filtering, ICA, artifact rejection).
"""

# %% Imports
from .hypyp_adapter import epochs_to_phase, epochs_to_plv_graphs

__all__ = [
    "epochs_to_phase",
    "epochs_to_plv_graphs",
]
