"""
Hyperbolic embedding of simulated signals.

Embeds the channels of a signal into the Poincare ball, the geometry that Li et al. (2026, HEEGNet) report
for scalp and inter-brain EEG embeddings. Uses NumPy and scikit-learn.
"""

# %% Imports
from .embed import hyperbolic_embedding
from .hyperbolic import poincare_distance, poincare_distance_matrix, poincare_exp0

__all__ = [
    "hyperbolic_embedding",
    "poincare_distance",
    "poincare_distance_matrix",
    "poincare_exp0",
]
