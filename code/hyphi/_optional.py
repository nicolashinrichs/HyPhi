"""Name the extra to install when an optional dependency is missing."""

from __future__ import annotations

__all__ = ["needs_extra"]


class needs_extra:  # noqa: N801 (reads as a statement: ``with needs_extra("stats"): import ...``)
    """
    Context manager around a lazy import of an optional dependency.

    An ``ImportError`` raised inside the block is passed on unchanged, with a note that names the
    extra which brings the missing package (``pip install 'hyphi[<extra>]'``).
    """

    def __init__(self, extra: str) -> None:
        self.extra = extra

    def __enter__(self) -> None:
        """Enter the block."""

    def __exit__(self, exc_type: object, exc: BaseException | None, traceback: object) -> None:
        """Add the install hint to an ``ImportError``."""
        if isinstance(exc, ImportError):
            exc.add_note(f"This needs an optional dependency. Install it with: pip install 'hyphi[{self.extra}]'")
