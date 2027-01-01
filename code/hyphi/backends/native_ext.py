"""
Native C++/CUDA/Metal backend via the optional ``hyphi_native`` extension.

The extension is built from ``native/`` and computes 1d curvature on the CPU (float64), with
CUDA (float64) or with Metal (float32), selected by ``device``. ``pip install hyphi`` does
not build it. To build it::

    pip install ./native                                       # CPU C++ only
    pip install ./native -C cmake.define.HYPHI_NATIVE_CUDA=ON  # + CUDA
    pip install ./native -C cmake.define.HYPHI_NATIVE_METAL=ON # + Metal

See ``native/README.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import CurvatureBackend

if TYPE_CHECKING:
    from .graph_io import GraphArrays

__all__ = ["NativeExtBackend"]


def _import_native():
    try:
        import hyphi_native  # type: ignore  # noqa: PLC0415
    except ImportError:
        return None
    return hyphi_native


class NativeExtBackend(CurvatureBackend):
    """
    Backend of the compiled extension ``hyphi_native``.

    Parameters
    ----------
    device : {"cpu", "cuda", "metal"}
        ``"cpu"`` (float64), ``"cuda"`` (float64, needs a CUDA build and an NVIDIA GPU) or
        ``"metal"`` (float32, needs a Metal build on Apple Silicon).

    """

    name = "native"
    device_kind = "cpu"
    compute_dtype = "float64"

    def __init__(self, device: str = "cpu") -> None:
        """Select the device (``cpu``, ``cuda`` or ``metal``)."""
        self.device = device
        self.device_kind = "cuda" if device == "cuda" else "metal" if device == "metal" else "cpu"
        self.compute_dtype = "float32" if device == "metal" else "float64"

    @classmethod
    def is_available(cls) -> bool:
        """Report whether the compiled ``hyphi_native`` extension is importable."""
        return _import_native() is not None

    def forman_curvature(
        self,
        graph: GraphArrays,
        method: str = "1d",
        face_weight: str = "area",  # noqa: ARG002 (used by augmented only, which this backend rejects)
    ) -> np.ndarray:
        """Per-edge 1d Forman curvature from the extension."""
        if method != "1d":
            raise NotImplementedError(
                f"NativeExtBackend implements method='1d' only; got {method!r}. "
                "The dispatcher falls back to the NumPy backend for 'augmented'."
            )
        native = _import_native()
        if native is None:
            raise RuntimeError("hyphi_native is not built. See native/README.md.")
        if graph.n_edges == 0:
            return np.zeros(0, dtype=np.float64)
        if graph.n_nodes > np.iinfo(np.int32).max:
            raise ValueError(
                f"NativeExtBackend: {graph.n_nodes} nodes exceeds the int32 index limit of the native kernels."
            )

        ei = graph.ei.astype(np.int32)
        ej = graph.ej.astype(np.int32)
        we = graph.we.astype(np.float64)
        try:
            out = native.forman_1d(graph.n_nodes, ei, ej, we, self.device)
        except RuntimeError:
            # The device was not compiled in or is not present: compute on the CPU.
            if self.device == "cpu":
                raise
            out = native.forman_1d(graph.n_nodes, ei, ej, we, "cpu")
        return np.asarray(out, dtype=np.float64)
