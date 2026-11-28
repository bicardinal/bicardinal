from __future__ import annotations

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


class TextExtractor(Extractor):
    modality = Modality.TEXT

    def extract(self, data: bytes, *, filename: str | None = None) -> ExtractResult:
        return ExtractResult(segments=[decode_text(data)], modality=self.modality)
