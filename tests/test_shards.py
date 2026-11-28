from __future__ import annotations

import json

import bicardinal
from bicardinal import Bicardinal
from bicardinal import Config
from test_e2e import FakeMistral
from test_e2e import FakeOpenAI

DOCS = {
    f"f{i:02d}.txt": f"Document {i} is about topic {i % 5}, filed under {i * 7}.".encode()
    for i in range(40)
}


def _store(root, monkeypatch, shards: int) -> Bicardinal:
    monkeypatch.setattr(bicardinal, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(bicardinal, "Mistral", FakeMistral)
    return Bicardinal(
        root,
        config=Config(chunk_size=64, overlap=0.1, shard_count=shards, n_jobs=shards),
        openai_api_key="test",
        mistral_api_key="test",
    )


def _fill(col) -> None:
    col.init("build")
    for name, data in DOCS.items():
        col.ingest(name, data)
    assert col.finalize() == {}


def _shards_on_disk(path) -> tuple[int, int, int]:
    def store(name):
        return json.loads((path / name / "manifest.json").read_text())["shard_count"]

    index = dict(
        line.split("=", 1) for line in (path / "index.manifest").read_text().splitlines() if "=" in line
    )
    return int(index["n_shards"]), store("payload"), store("catalog")


def _works(col) -> None:
    status = col.status()
    assert status.n_files == len(DOCS)
    assert len(col.read_chunks("f07.txt")) == 1
    hits = col.search("Document 13", k=40)
    assert {h.filename for h in hits} == set(DOCS)  # every shard answers
    assert col.search_in_file("topic", "f21.txt", k=1)[0].filename == "f21.txt"


def test_a_new_collection_is_built_with_the_configured_shards(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, 4)
    col = store.create("docs")
    _fill(col)
    assert _shards_on_disk(tmp_path / "docs") == (4, 4, 4)
    _works(col)
    col.close()


def test_a_collection_reopens_at_the_shards_it_was_built_with(tmp_path, monkeypatch):
    old = _store(tmp_path, monkeypatch, 1).create("old")
    _fill(old)
    old.close()
    new = _store(tmp_path, monkeypatch, 4).create("new")
    _fill(new)
    new.close()

    # A store configured otherwise opens both, each at its own count, and
    # new files land in their existing shards.
    for shards in (4, 1, 7):
        store = _store(tmp_path, monkeypatch, shards)
        for name, built in (("old", 1), ("new", 4)):
            col = store.open(name)
            assert _shards_on_disk(tmp_path / name) == (built, built, built)
            _works(col)
            col.close()

    col = _store(tmp_path, monkeypatch, 4).open("old")
    col.init("insert")
    col.ingest("late.txt", b"A late document about topic 9.")
    assert col.finalize() == {}
    assert _shards_on_disk(tmp_path / "old") == (1, 1, 1)
    assert col.search("late document topic 9", k=1)[0].filename == "late.txt"
    col.close()
