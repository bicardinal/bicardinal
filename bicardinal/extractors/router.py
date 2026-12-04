from __future__ import annotations

import magic

from ..office.exceptions import EmptyFile
from ..office.exceptions import UnsupportedFileType
from ..office.types import Modality
from .base import Extractor
from .base import ExtractResult
from .sheet import is_workbook
from .sheet import looks_like_csv
from .text import decode_text

MIME_TO_MODALITY: dict[str, Modality] = {
    "application/pdf": Modality.PDF,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": Modality.DOCX,
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": Modality.SHEET,
    "application/vnd.ms-excel.sheet.macroEnabled.12": Modality.SHEET,
    "text/csv": Modality.SHEET,
    # JSON is text a reader can walk by its keys; libmagic files it outside
    # text/*.
    "application/json": Modality.TEXT,
    "application/x-ndjson": Modality.TEXT,
    "image/png": Modality.IMAGE,
    "image/jpeg": Modality.IMAGE,
    "image/webp": Modality.IMAGE,
    "image/gif": Modality.IMAGE,
    "audio/mpeg": Modality.AUDIO,
    "audio/wav": Modality.AUDIO,
    "audio/x-wav": Modality.AUDIO,
    "audio/mp4": Modality.AUDIO,
    "audio/x-m4a": Modality.AUDIO,
    "audio/ogg": Modality.AUDIO,
    "audio/flac": Modality.AUDIO,
}

MIME_TO_EXTENSION: dict[str, str] = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.ms-excel.sheet.macroEnabled.12": ".xlsm",
    "text/csv": ".csv",
    "text/plain": ".txt",
    "application/json": ".json",
    "application/x-ndjson": ".jsonl",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
}


_ZIP_MIMES = {"application/zip", "application/x-zip-compressed", "application/octet-stream"}


class Router:
    def __init__(self, extractors: dict[Modality, Extractor]) -> None:
        self._extractors = extractors

    def detect(self, data: bytes) -> tuple[Modality, str, str]:
        if not data:
            raise EmptyFile("empty input")
        mime = magic.from_buffer(data, mime=True)
        modality = MIME_TO_MODALITY.get(mime)
        if modality is None and mime in _ZIP_MIMES and is_workbook(data):
            # libmagic names some workbooks by their container alone.
            mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            modality = Modality.SHEET
        if modality is None and mime == "text/plain" and looks_like_csv(decode_text(data[:65536])):
            mime, modality = "text/csv", Modality.SHEET
        if modality is None and mime.startswith("text/"):
            modality = Modality.TEXT  # any text/* -> plain text extractor
        if modality is None:
            raise UnsupportedFileType(mime)
        ext = MIME_TO_EXTENSION.get(mime, ".txt" if modality is Modality.TEXT else "")
        return modality, mime, f"upload{ext}"

    def extract(self, data: bytes, *, filename: str | None = None) -> ExtractResult:
        modality, mime, suggested = self.detect(data)
        extractor = self._extractors.get(modality)
        if extractor is None:
            raise UnsupportedFileType(f"no extractor for {modality.value} ({mime})")
        return extractor.extract(data, filename=filename or suggested)
