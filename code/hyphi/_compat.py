"""
Unpickler for graphs and arrays that were written with other versions of NumPy or NetworkX (issue #79).

It reads ``numpy._core`` as ``numpy.core`` and replaces the ``networkx.classes.graph.Graph`` and
``networkx.classes.reportviews.*View`` classes of an older NetworkX by small local classes, so that the
``_adj`` dictionary can be read.
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any, ClassVar

__all__ = ["CompatUnpickler", "load_compat_pickle"]


class _CompatGraph:
    """Replacement for the ``Graph`` class of an older NetworkX.

    The pickled state goes into ``__dict__``, from where the loader reads ``_adj``.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Ignore all arguments."""

    def __setstate__(self, state: object) -> None:
        """Put the pickled state into ``__dict__`` if it is a dictionary."""
        if isinstance(state, dict):
            for key, value in state.items():
                self.__dict__[str(key)] = value


class _CompatView:
    """Replacement for the report views of an older NetworkX (``NodeView``, ``EdgeView``, ...).

    They are not needed to read the adjacency.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Ignore all arguments."""

    def __setstate__(self, state: object) -> None:
        """Keep the pickled state."""
        self.__dict__["_state"] = state


class CompatUnpickler(pickle.Unpickler):
    """Unpickler that finds the classes of other NumPy and NetworkX versions."""

    _VIEW_NAMES: ClassVar[set[str]] = {
        "NodeView",
        "NodeDataView",
        "EdgeView",
        "OutEdgeView",
        "InEdgeView",
        "MultiEdgeView",
        "OutMultiEdgeView",
        "InMultiEdgeView",
        "EdgeDataView",
        "OutEdgeDataView",
        "InEdgeDataView",
        "MultiEdgeDataView",
        "OutMultiEdgeDataView",
        "InMultiEdgeDataView",
    }

    def find_class(self, module: str, name: str) -> object:
        """Find a pickled class, with the replacements named above.

        Parameters
        ----------
        module
            Module name in the pickle.
        name
            Class name in the pickle.

        Returns
        -------
        object
            The class.
        """
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core")
        if module == "networkx.classes.graph" and name == "Graph":
            return _CompatGraph
        if module == "networkx.classes.reportviews" and name in self._VIEW_NAMES:
            return _CompatView
        return super().find_class(module, name)


def load_compat_pickle(path: str | Path) -> Any:
    """Load a pickle with :class:`CompatUnpickler`.

    Parameters
    ----------
    path
        Path to the pickle file to load.

    Returns
    -------
    Any
        The unpickled object.
    """
    raw = Path(path).read_bytes()
    return CompatUnpickler(io.BytesIO(raw)).load()
