"""
Helpers for large runs: threads per process, parallel map, HDF5 store.

- :func:`limit_blas_threads` sets the math libraries to one thread per process, and
  :func:`resolve_concurrency` shares the cores between processes and threads.
- :func:`map_curvature_series` computes a series of graphs in one or several processes.
- :class:`CurvatureStore` writes the results of many windows into one compressed HDF5 file
  per writer and joins these files, because millions of small files are slow on the file
  systems of a cluster.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import warnings

import numpy as np

__all__ = [
    "CurvatureStore",
    "limit_blas_threads",
    "map_curvature_series",
    "resolve_concurrency",
]

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


# Backends with a GPU device context, which does not survive fork or forkserver.
_GPU_BACKENDS = frozenset({"mlx", "cupy", "native"})


def limit_blas_threads(n: int = 1) -> None:
    """
    Pin BLAS/OpenMP thread pools to ``n`` threads per process.

    Call it before NumPy is imported in a worker process. A value that is already set in
    the environment is kept.

    Parameters
    ----------
    n : int
        Threads per process (default 1).

    """
    for var in _THREAD_ENV_VARS:
        os.environ.setdefault(var, str(n))


def resolve_concurrency(n_procs: int, n_items: int, cores: int | None = None) -> tuple[int, int]:
    """
    Share the cores between processes and threads.

    Parameters
    ----------
    n_procs : int
        Requested outer (process) parallelism.
    n_items : int
        Number of work items; the outer pool is never larger than this.
    cores : int, optional
        Core budget (default ``os.cpu_count()``).

    Returns
    -------
    tuple of int
        ``(outer, inner)`` with ``outer >= 1``, ``inner >= 1``, and
        ``outer * inner <= cores``.

    """
    if cores is None or cores < 1:
        cores = os.cpu_count() or 1
    n_procs = n_procs if n_procs is not None else 1
    n_items = n_items if n_items is not None else 1
    outer = max(1, min(max(1, n_procs), max(1, n_items), cores))
    inner = max(1, cores // outer)
    return outer, inner


def _safe_start_method() -> str:
    """
    Pick a multiprocessing start method.

    ``fork`` can deadlock after a Metal context or a threaded BLAS pool has been started,
    so ``forkserver`` comes first, then ``spawn``, then ``fork``.
    """
    available = mp.get_all_start_methods()
    for method in ("forkserver", "spawn", "fork"):
        if method in available:
            return method
    return available[0]


def _series_worker(args):
    from . import forman_curvature  # noqa: PLC0415

    warnings.filterwarnings("ignore")
    graph, method, backend, weight, face_weight = args
    return forman_curvature(graph, method=method, backend=backend, weight=weight, face_weight=face_weight)


def map_curvature_series(
    graphs,
    method: str = "1d",
    backend: str | None = None,
    weight: str = "weight",
    n_procs: int = 1,
    face_weight: str = "area",
):
    """
    Compute per-edge curvature over a series of graphs, optionally in parallel.

    One process is usually fastest for the array backends. Several help the reference
    backend or very large graphs; each worker then uses one BLAS thread. GPU backends
    always run in one process.

    Parameters
    ----------
    graphs : sequence of networkx.Graph
        The graph series (e.g. sliding windows).
    method : {"1d", "augmented"}
        Curvature notion.
    backend : str or None
        Backend selector (see :func:`hyphi.backends.get_backend`).
    weight : str
        Edge weight attribute.
    n_procs : int
        Outer process parallelism; ``1`` runs in-process.
    face_weight : {"area", "unit"}
        Triangle weight for ``method="augmented"``; see :func:`hyphi.backends.forman_curvature`.

    Returns
    -------
    list of numpy.ndarray
        Per-graph per-edge curvature arrays, in input order.

    """
    from . import forman_curvature, get_backend  # noqa: PLC0415

    graphs = list(graphs)
    # A worker that starts a GPU device context again can die, and pool.map() then never returns
    # (about 35% of the runs with Metal). GPU backends therefore run in this process.
    is_gpu = get_backend(backend or "auto").name in _GPU_BACKENDS
    if n_procs <= 1 or len(graphs) <= 1 or is_gpu:
        return [
            forman_curvature(g, method=method, backend=backend, weight=weight, face_weight=face_weight) for g in graphs
        ]

    outer, _ = resolve_concurrency(n_procs, len(graphs))
    limit_blas_threads(1)
    ctx = mp.get_context(_safe_start_method())
    with ctx.Pool(outer, initializer=limit_blas_threads) as pool:
        return pool.map(_series_worker, [(g, method, backend, weight, face_weight) for g in graphs])


class CurvatureStore:
    """
    HDF5 file with the curvatures of a series.

    Holds one compressed dataset per key. Parallel writers each need a file of their own;
    :meth:`merge_shards` joins these files without compressing them again.

    Parameters
    ----------
    path : str
        Output HDF5 path.
    mode : str
        h5py file mode (default ``"a"``).

    Notes
    -----
    ``h5py`` is an optional dependency; install it with ``pip install
    'hyphi[hpc]'``. Datasets use gzip compression with the shuffle filter.

    """

    def __init__(self, path: str, mode: str = "a") -> None:
        """Open (or create) the HDF5 store at ``path`` in h5py file ``mode``."""
        self._h5py = self._require_h5py()
        self.path = path
        self._file = self._h5py.File(path, mode)

    @staticmethod
    def _require_h5py():
        try:
            import h5py  # noqa: PLC0415  # ty:ignore[unresolved-import]
        except ImportError as exc:
            raise ImportError("CurvatureStore needs h5py. Install it with: pip install 'hyphi[hpc]'") from exc
        return h5py

    def save(self, key: str, array: np.ndarray, attrs: dict | None = None) -> None:
        """Write ``array`` under ``key`` with gzip+shuffle, plus optional attrs."""
        arr = np.ascontiguousarray(array)
        if key in self._file:
            del self._file[key]
        dset = self._file.create_dataset(
            key,
            data=arr,
            chunks=True,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        for k, v in (attrs or {}).items():
            dset.attrs[k] = v

    def load(self, key: str) -> np.ndarray:
        """Read the dataset stored at ``key`` as a NumPy array."""
        return self._file[key][()]

    def keys(self) -> list[str]:
        """Return the top-level dataset/group keys in the store."""
        return list(self._file.keys())

    def close(self) -> None:
        """Flush and close the underlying HDF5 file."""
        self._file.close()

    def __enter__(self) -> CurvatureStore:
        """Enter the context manager, returning the open store."""
        return self

    def __exit__(self, *exc) -> None:
        """Close the underlying HDF5 file on context exit."""
        self.close()

    @classmethod
    def merge_shards(cls, out_path: str, shard_paths: list[str]) -> None:
        """
        Join the files of several writers into one.

        The top-level objects of each file go into a group of their own in ``out_path``.

        Parameters
        ----------
        out_path : str
            Destination HDF5 path.
        shard_paths : list of str
            Shard files written by independent workers (one writer each).

        """
        h5py = cls._require_h5py()
        with h5py.File(out_path, "w") as dst:
            for i, shard in enumerate(shard_paths):
                with h5py.File(shard, "r") as src:
                    grp = dst.create_group(f"shard_{i:04d}")
                    for key in src:
                        src.copy(key, grp)
