"""Get a figure file from the source archive of an arXiv article."""

from __future__ import annotations

import io
import tarfile


class FigureError(ValueError):
    """A figure does not have the expected content."""


def figure_file(archive: bytes, name: str) -> bytes:
    """Return the content of one file in the source archive of an article."""
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        try:
            member = tar.extractfile(name)
        except KeyError:
            member = None
        if member is None:
            raise FigureError(f"{name}: not in the source archive")
        return member.read()
