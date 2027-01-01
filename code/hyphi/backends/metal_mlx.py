"""
Apple Metal backend via MLX (Apple Silicon GPU, float32).

Computes the closed form of 1d Forman-Ricci curvature (:mod:`hyphi.backends.base`) on the
Apple GPU. Metal has no float64 support, so the backend computes in float32 and returns
float64. The relative error against the float64 reference is around 1e-6, and the absolute
error grows with the curvature (a few 1e-3 where the curvature is of order 1e2).

The sums run in parallel, and the order of float32 additions changes the last bits, so
repeated runs can differ by about 1e-6 in relative terms. Use the ``numpy`` backend for
numbers that have to be reproduced exactly, and this one for speed on large series.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import CurvatureBackend

if TYPE_CHECKING:
    from .graph_io import GraphArrays

__all__ = ["MlxBackend"]


class MlxBackend(CurvatureBackend):
    """Apple Metal backend via MLX (float32), for 1d curvature."""

    name = "mlx"
    device_kind = "metal"
    compute_dtype = "float32"

    @classmethod
    def is_available(cls) -> bool:
        """Report whether MLX and a usable Apple Metal GPU are present."""
        try:
            import mlx.core as mx  # noqa: PLC0415  # ty: ignore[unresolved-import]  # optional Apple-silicon backend

            probe = mx.sqrt(mx.array([4.0], dtype=mx.float32))
            mx.eval(probe)
        except Exception:  # noqa: BLE001
            return False
        return True

    def forman_curvature(
        self,
        graph: GraphArrays,
        method: str = "1d",
        face_weight: str = "area",  # noqa: ARG002 (used by augmented only, which this backend rejects)
    ) -> np.ndarray:
        """
        Per-edge 1d Forman curvature on the Metal GPU (float32).

        ``augmented`` is not implemented here; the dispatcher uses the NumPy backend.
        """
        if method != "1d":
            raise NotImplementedError(
                f"MlxBackend implements method='1d' only; got {method!r}. "
                "The dispatcher falls back to a CPU backend for 'augmented'."
            )
        import mlx.core as mx  # noqa: PLC0415  # ty: ignore[unresolved-import]  # optional Apple-silicon backend

        if graph.n_edges == 0:
            return np.zeros(0, dtype=np.float64)
        if graph.n_nodes > np.iinfo(np.int32).max:
            raise ValueError(f"MlxBackend: {graph.n_nodes} nodes exceeds the int32 index limit.")

        ei = mx.array(graph.ei.astype(np.int32))
        ej = mx.array(graph.ej.astype(np.int32))
        we = mx.array(graph.we.astype(np.float32))

        inv_sqrt = 1.0 / mx.sqrt(we)
        s = mx.zeros(graph.n_nodes, dtype=mx.float32)
        s = s.at[ei].add(inv_sqrt)
        s = s.at[ej].add(inv_sqrt)
        curv = 4.0 - mx.sqrt(we) * (s[ei] + s[ej])
        mx.eval(curv)
        return np.array(curv, copy=True).astype(np.float64)
