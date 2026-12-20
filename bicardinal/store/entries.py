from __future__ import annotations

import json
import math
import re
from pathlib import Path

import brinicle

from ..office.types import CatalogEntry
from ..text import words

_OTHER_WEIGHT = 0.5  # a word found outside the title, against one in it
_WHOLE, _START, _INSIDE = 1.0, 0.7, 0.4

# Arabic writes "the", and "and the", "with the" and so on, as part of the word.
_ARTICLES = ("ال", "وال", "بال", "فال", "كال", "لل")
# Written without spaces, so a short word is normally found inside a run.
_UNSPACED = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff]")


class EntryStore:
    """What the catalog says about each file, keyed by its filename. A file
    nobody described has no entry here and is listed under its filename."""

    def __init__(self, path: str | Path, *, shard_count: int = 4) -> None:
        self._store = brinicle.PayloadStore().init(str(path), shard_count=shard_count)

    def get(self, filenames: list[str]) -> list[CatalogEntry]:
        values = self._store.retrieve(filenames) if filenames else []
        out = []
        for filename, value in zip(filenames, values):
            raw = json.loads(value) if value is not None else {}
            out.append(
                CatalogEntry(
                    filename=filename,
                    title=raw.get("title") or filename,
                    description=raw.get("description"),
                    metadata=raw.get("metadata") or {},
                )
            )
        return out

    def update(self, filename: str, changes: dict) -> None:
        value = self._store.retrieve([filename])[0]
        raw = json.loads(value) if value is not None else {}
        raw.update(changes)
        self._store.upsert([filename], [json.dumps(raw, allow_nan=False)])

    def delete(self, filename: str) -> None:
        self._store.delete([filename])

    def close(self) -> None:
        self._store.close()

    def destroy(self) -> None:
        self._store.destroy()


def _searchable(*texts: str) -> str:
    """Words with a space on both sides, so that a word, the start of one and
    a part of one are all plain substring tests."""
    return f" {' '.join(w for t in texts for w in words(t))} "


def _query_words(query: str) -> list[str]:
    out = []
    for word in words(query):
        for article in _ARTICLES:
            if word.startswith(article) and len(word) - len(article) >= 3:
                word = word[len(article):]
                break
        out.append(word)
    return list(dict.fromkeys(out))


def _closeness(word: str, text: str) -> float:
    if word not in text:
        return 0.0
    if f" {word} " in text:
        return _WHOLE
    if "\u0600" <= word[0] <= "\u06ff" and any(f" {a}{word} " in text for a in _ARTICLES):
        return _WHOLE
    if f" {word}" in text:
        return _START
    # "in" is inside "cooking", which says nothing.
    return _INSIDE if len(word) >= 3 or _UNSPACED.search(word) else 0.0


def search_entries(entries: list[CatalogEntry], query: str) -> list[CatalogEntry]:
    """The entries that hold any word of ``query``, best first. A word counts
    more in the title than elsewhere, whole than as part of another, and the
    fewer entries hold it."""
    wanted = _query_words(query)
    rows = []
    for entry in entries:
        title = _searchable(entry.title)
        other = _searchable(
            entry.filename, entry.description or "", *(str(v) for v in entry.metadata.values())
        )
        found = [max(_closeness(w, title), _OTHER_WEIGHT * _closeness(w, other)) for w in wanted]
        if any(found):
            rows.append((found, len(title), entry))
    holding = [sum(1 for found, _, _ in rows if found[i]) for i in range(len(wanted))]
    rarity = [math.log(1 + len(entries) / n) if n else 0.0 for n in holding]

    def rank(row):
        found, length, _ = row
        return -sum(f * r for f, r in zip(found, rarity)), length  # then the shorter title

    return [entry for _, _, entry in sorted(rows, key=rank)]
