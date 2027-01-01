"""
NVIDIA CUDA backend via CuPy (GPU, float64).

Computes the closed form of 1d Forman-Ricci curvature (:mod:`hyphi.backends.base`) as the
NumPy backend does, with ``cp`` in place of ``np`` and ``cupyx.scatter_add`` for the sums
per node. The tests require the same agreement with the reference (``< 1e-10``) as for the
NumPy backend; they and ``experiments/scripts/bench_curvature_backends.py`` cover this
backend when a CUDA device is present.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import CurvatureBackend

if TYPE_CHECKING:
    from .graph_io import GraphArrays

__all__ = ["CupyBackend"]


class CupyBackend(CurvatureBackend):
    """NVIDIA CUDA backend via CuPy (float64), for 1d curvature."""

    name = "cupy"
    device_kind = "cuda"
    compute_dtype = "float64"

    @classmethod
    def is_available(cls) -> bool:
        """Report whether CuPy imports and at least one CUDA device is present."""
        try:
            import cupy as cp  # noqa: PLC0415  # ty:ignore[unresolved-import]

            return cp.cuda.runtime.getDeviceCount() > 0
        except Exception:  # noqa: BLE001
            return False

    def forman_curvature(
        self,
        graph: GraphArrays,
        method: str = "1d",
        face_weight: str = "area",  # noqa: ARG002 (used by augmented only, which this backend rejects)
    ) -> np.ndarray:
        """
        Per-edge 1d Forman curvature on a CUDA GPU (float64).

        ``augmented`` is not implemented here; the dispatcher uses the NumPy backend.
        """
        if method != "1d":
            raise NotImplementedError(
                f"CupyBackend implements method='1d' only; got {method!r}. "
                "The dispatcher falls back to the NumPy backend for 'augmented'."
            )
        import cupy as cp  # noqa: PLC0415  # ty:ignore[unresolved-import]
        from cupyx import scatter_add  # noqa: PLC0415  # ty:ignore[unresolved-import]

        if graph.n_edges == 0:
            return np.zeros(0, dtype=np.float64)

        ei = cp.asarray(graph.ei)
        ej = cp.asarray(graph.ej)
        we = cp.asarray(graph.we)

        inv_sqrt = 1.0 / cp.sqrt(we)
        s = cp.zeros(graph.n_nodes, dtype=cp.float64)
        scatter_add(s, ei, inv_sqrt)
        scatter_add(s, ej, inv_sqrt)
        curv = 4.0 - cp.sqrt(we) * (s[ei] + s[ej])
        return cp.asnumpy(curv).astype(np.float64)
