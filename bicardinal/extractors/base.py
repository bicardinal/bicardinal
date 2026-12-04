from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any

from ..office.types import Modality
from ..office.types import Usage


@dataclass
class ExtractBatch:
    """One piece of an extraction that runs in pieces: which piece, of how
    many, the text it produced, and what it cost on its own."""

    index: int
    total: int
    segments: list[str]
    usage: Usage = field(default_factory=Usage)
    # An image's description, written by vision alongside its text; None for
    # everything that is described later from its chunks.
    descriptions: list[str] | None = None
    # This piece of the file's readable document: the whole document for a
    # single-piece type, the batch's pages for a PDF. join_documents puts the
    # pieces back together.
    document: Any = None
    modality: Modality | None = None


@dataclass
class ExtractResult:
    segments: list[str]
    modality: Modality
    prebuilt_descriptions: list[str] | None = None
    usage: Usage = field(default_factory=Usage)
    # The file as a readable tree of plain JSON values, keeping the structure
    # the segments flatten away: a PDF's pages, a sheet's rows, a JSON file's
    # own keys. What read, grep and query run on.
    document: Any = None


class Extractor:
    """Base class for modality extractors: bytes -> ExtractResult."""

    modality: Modality

    def extract(self, data: bytes, *, filename: str | None = None) -> ExtractResult:
        raise NotImplementedError


def join_documents(parts: list[Any]) -> Any:
    """One readable document from the pieces ``extract_batches`` yielded, in
    order. A PDF's batches each carry ``{"pages": [...]}`` and their pages are
    concatenated; every other type comes as one piece, returned as it is."""
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    if all(isinstance(p, dict) and set(p) == {"pages"} for p in parts):
        return {"pages": [page for p in parts for page in p["pages"]]}
    raise ValueError("only a PDF's page batches can be joined")
