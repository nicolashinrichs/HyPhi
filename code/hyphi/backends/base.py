"""
Interface of the curvature backends, and the formulas they compute.

1d Forman-Ricci curvature, unit node weights
--------------------------------------------
For an undirected weighted graph with edge weight ``w(e)`` on edge ``e = (u, v)``
and node weights set to 1, the combinatorial 1d Forman-Ricci curvature is

    F(u, v) = w(e) * ( 1/w(e) + 1/w(e)
                       - sum_{x ~ u, x != v} 1 / sqrt(w(e) * w(u, x))
                       - sum_{y ~ v, y != u} 1 / sqrt(w(e) * w(v, y)) )

With ``S(u) = sum_{x ~ u} 1 / sqrt(w(u, x))`` per node this becomes

    F(u, v) = 4 - sqrt(w(e)) * ( S(u) + S(v) )                         (1d)

which every backend computes. ``code/tests/test_backends.py`` compares it with the loop of
``GraphRicciCurvature`` (differences below ``1e-10``).

The ``augmented`` notion (AFRC) also needs the triangles of every edge. The NumPy backend
computes it with sparse products; the backends that implement ``1d`` only leave it to that
one. Its default triangle weight is the area face ``(w_e w_a w_b)^(2/3)``
(``face_weight="area"``), which makes it invariant to a common gain on all edge
weights; ``face_weight="unit"`` gives the ``GraphRicciCurvature`` value.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from .graph_io import GraphArrays

__all__ = ["CurvatureBackend"]


class CurvatureBackend(ABC):
    """
    Base class of the curvature backends.

    A backend has a :attr:`name` and a :attr:`device_kind` (``"cpu"``, ``"cuda"`` or
    ``"metal"``). :meth:`is_available` says whether it can run on this machine, and
    :meth:`forman_curvature` computes the curvature of every edge.
    """

    #: Short stable identifier used in the registry and ``HYPHI_BACKEND``.
    name: str = "abstract"
    #: One of ``"cpu"``, ``"cuda"``, ``"metal"``.
    device_kind: str = "cpu"
    #: Floating dtype the kernel computes in.
    compute_dtype: str = "float64"

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """
        Return ``True`` if this backend can run on the current machine.

        A missing dependency or device gives ``False`` and raises nothing.
        """

    @abstractmethod
    def forman_curvature(self, graph: GraphArrays, method: str = "1d", face_weight: str = "area") -> np.ndarray:
        """
        Compute per-edge Forman-Ricci curvature.

        Parameters
        ----------
        graph : GraphArrays
            The arrays from :func:`hyphi.backends.graph_io.graph_to_arrays`.
        method : {"1d", "augmented"}
            Curvature notion. ``"1d"`` is the closed form above; ``"augmented"``
            adds triangle/face corrections.
        face_weight : {"area", "unit"}
            Triangle weight for ``"augmented"`` (ignored by ``"1d"``). ``"area"`` (default)
            weights a triangle by ``(w_e w_a w_b)^(2/3)`` and keeps the curvature invariant to a
            common gain ``w -> c * w``; ``"unit"`` is the ``GraphRicciCurvature`` convention
            (every triangle has weight 1). The two agree on binary graphs.

        Returns
        -------
        numpy.ndarray
            ``float64`` curvature of every edge in ``graph`` edge order, in host memory.

        """

    def __repr__(self) -> str:
        """Return a concise representation naming the backend, device and dtype."""
        return f"<{type(self).__name__} name={self.name!r} device={self.device_kind!r} dtype={self.compute_dtype!r}>"
