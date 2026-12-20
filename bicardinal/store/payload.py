from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import brinicle

from ..office.types import ChunkRecord


def _encode_record(record: ChunkRecord) -> str:
    """The record as JSON, without what reading it back can fill in: a place
    it does not have, and a description that only repeats the text."""
    raw = {k: v for k, v in asdict(record).items() if v is not None}
    if record.description == record.raw_text:
        del raw["description"]
    text = json.dumps(raw, ensure_ascii=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:  # half a character: only an escape can hold it
        return json.dumps(raw)
    return text


def _decode_record(value: str) -> ChunkRecord:
    raw = json.loads(value)
    raw.setdefault("description", raw["raw_text"])
    return ChunkRecord(**raw)


class PayloadStore:
    """Thin wrapper over brinicle.PayloadStore, ChunkRecord in, ChunkRecord out."""

    def __init__(self, path: str | Path, *, shard_count: int = 4) -> None:
        self._store = brinicle.PayloadStore().init(str(path), shard_count=shard_count)

    @staticmethod
    def _encode(records: dict[str, ChunkRecord]) -> tuple[list[str], list[str]]:
        ids = list(records.keys())
        values = [_encode_record(r) for r in records.values()]
        return ids, values

    def insert(self, records: dict[str, ChunkRecord]) -> None:
        ids, values = self._encode(records)
        self._store.insert(ids, values)

    def upsert(self, records: dict[str, ChunkRecord]) -> None:
        ids, values = self._encode(records)
        self._store.upsert(ids, values)

    def get(self, chunk_ids: list[str]) -> list[ChunkRecord | None]:
        values = self._store.retrieve(chunk_ids)
        return [_decode_record(v) if v is not None else None for v in values]

    def delete(self, chunk_ids: list[str]) -> int:
        return self._store.delete(chunk_ids)

    def close(self):
        return self._store.close()

    def destroy(self):
        return self._store.destroy()
