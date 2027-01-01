"""
MEG hyperscanning: FIF input and phase-based connectivity.

MEG records fast oscillations like EEG, so phases and PLV graphs come from
:mod:`hyphi.preprocessing`. This subpackage adds FIF input through MNE and the weighted phase-lag index,
which ignores zero-lag coupling. Time courses of sources can be used like sensor channels. MNE is
imported when a FIF file is read.
"""

# %% Imports
from .connectivity import meg_to_plv_graphs, windowed_wpli
from .io import load_fif

__all__ = [
    "load_fif",
    "meg_to_plv_graphs",
    "windowed_wpli",
]
