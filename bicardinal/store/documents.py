from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import brinicle

from ..reader import check_document


@dataclass
class StoredDocument:
    """A file's readable document, and how it was added."""

    modality: str | None
    indexed: bool
    document: Any


class DocumentStore:
    """Each file's readable document, keyed by its filename.

    A file added by ``ingest_prepared`` without a document has no entry
    here: it is searchable, not readable. Nothing is cached: another handle
    or process may change a file at any time, and every read sees what is
    stored.
    """

    def __init__(self, path: str | Path, *, shard_count: int = 4) -> None:
        self._store = brinicle.PayloadStore().init(str(path), shard_count=shard_count)

    @staticmethod
    def _keys(filename: str) -> tuple[str, str]:
        # Two keys, so whether a file is indexed is known without parsing
        # its document. The prefixes keep any two filenames apart.
        return f"meta:{filename}", f"doc:{filename}"

    def put(self, filename: str, stored: StoredDocument, *, encoded: str | None = None) -> None:
        """Store a document; ``encoded`` is its JSON from ``check_document``
        when the caller has it already. Raises ValueError for a document
        that is not plain JSON, before anything is written."""
        body = encoded if encoded is not None else check_document(stored.document)
        meta_key, doc_key = self._keys(filename)
        self._store.upsert(
            [meta_key, doc_key],
            [json.dumps({"modality": stored.modality, "indexed": stored.indexed}), body],
        )

    def meta(self, filename: str) -> tuple[str | None, bool] | None:
        """(modality, indexed) for a file with a document, None otherwise."""
        value = self._store.retrieve([self._keys(filename)[0]])[0]
        if value is None:
            return None
        raw = json.loads(value)
        return raw["modality"], raw["indexed"]

    def get(self, filename: str) -> StoredDocument | None:
        meta, document = self._store.retrieve(list(self._keys(filename)))
        if meta is None or document is None:
            return None
        raw = json.loads(meta)
        return StoredDocument(raw["modality"], raw["indexed"], json.loads(document))

    def delete(self, filename: str) -> None:
        self._store.delete(list(self._keys(filename)))

    def close(self) -> None:
        self._store.close()

    def destroy(self) -> None:
        self._store.destroy()
