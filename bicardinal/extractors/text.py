from __future__ import annotations

import json
from typing import Any

from ..reader import check_document

from ..office.types import Modality
from .base import Extractor
from .base import ExtractResult


def decode_text(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):  # UTF-16 BOM
        return data.decode("utf-16")
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")  # never raises; final fallback


_JSON_LINES = (".jsonl", ".ndjson")


def _kept(value: Any) -> bool:
    """Whether a parsed value can be kept as a document: plain JSON, finite,
    not too deep."""
    try:
        check_document(value)
        return True
    except ValueError:
        return False


def _records(lines: list[str]) -> list | None:
    try:
        records = [json.loads(line) for line in lines]
    except (ValueError, RecursionError):
        return None
    return records if _kept(records) else None


def text_document(text: str, filename: str | None = None) -> Any:
    """Text as a readable document: a JSON file as its own tree, JSON Lines
    as the list of its records, anything else as the text itself, which is
    read by lines and characters.

    The name decides first: a ``.jsonl`` or ``.ndjson`` file is a list of
    records, even of one; a ``.json`` file any JSON value. Otherwise text
    that is one JSON object or array, or several lines that are each an
    object, is read as JSON. Whatever does not parse, or is not plain JSON
    within bicardinal's depth, stays text."""
    name = (filename or "").lower()
    stripped = text.strip()
    # Split on newlines only: JSON may hold U+2028 or U+0085 raw, which
    # str.splitlines would split a record on.
    lines = [line for line in stripped.split("\n") if line.strip()]
    if name.endswith(_JSON_LINES):
        records = _records(lines)
        return records if records is not None else text
    if name.endswith(".json") or stripped[:1] in ("{", "["):
        try:
            value = json.loads(stripped)
        except (ValueError, RecursionError):
            value = None
        else:
            # null is no document: a ".json" file of null stays its text.
            if value is not None and (name.endswith(".json") or isinstance(value, (dict, list))) and _kept(value):
                return value
    if len(lines) > 1 and all(line.lstrip()[:1] == "{" for line in lines):
        records = _records(lines)
        if records is not None:
            return records
    return text


class TextExtractor(Extractor):
    modality = Modality.TEXT

    def extract(self, data: bytes, *, filename: str | None = None) -> ExtractResult:
        text = decode_text(data)
        return ExtractResult(
            segments=[text], modality=self.modality, document=text_document(text, filename)
        )
