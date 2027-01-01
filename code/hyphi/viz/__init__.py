"""
Figures for dyadic hyperscanning results.

The dyadic side-by-side layout, the histogram of the edge curvatures, the node topography, and the
curvature-entropy time series and its animation. Every function returns a Matplotlib ``Figure`` (the
animation a ``FuncAnimation``) and neither shows nor saves it. Curvature is coloured on one diverging
scale that is symmetric about 0, negative red and positive blue (``style.curvature_cmap`` and
``style.curvature_norm``). Every plotting function takes ``theme="light"`` or ``theme="dark"``, for a
white or a dark page, and leaves Matplotlib's global settings alone.
"""

# %% Imports
from .distribution import plot_curvature_distribution
from .dyadic import plot_dyadic_graph
from .metrics import animate_curvature_entropy, plot_curvature_entropy
from .style import CURVATURE_CMAP, PERSON_COLORS, THEMES, curvature_cmap, curvature_norm, rc_params
from .topography import plot_node_topography

__all__ = [
    "CURVATURE_CMAP",
    "PERSON_COLORS",
    "THEMES",
    "animate_curvature_entropy",
    "curvature_cmap",
    "curvature_norm",
    "plot_curvature_distribution",
    "plot_curvature_entropy",
    "plot_dyadic_graph",
    "plot_node_topography",
    "rc_params",
]
