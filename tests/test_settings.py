"""A collection keeps the settings it was built with, and the engine opens it
with them, whatever its own config says."""

from __future__ import annotations

import json
import sys
import threading

import numpy as np
import pytest
from test_e2e import FakeMistral, FakeOpenAI

import bicardinal
from bicardinal import Bicardinal, Config, EmbedderUnavailable, SettingsMismatch

TEXT = "# Saffron\n\nSaffron is dried in a warm room. " * 3 + "\n\n# Salt\n\nSea salt is raked from shallow pans."


class FakeVoyage:
    """voyageai.Client's surface: a key and embed(), one token a word."""

    def __init__(self, api_key=None, **_):
        self.api_key = api_key

    def embed(self, texts, model, input_type, output_dimension, **_):
        class Result:
            pass

        result = Result()
        rows = []
        for t in texts:
            v = np.random.default_rng(list(t.encode())[:32]).normal(size=output_dimension)
            rows.append((v / np.linalg.norm(v)).tolist())
        result.embeddings = rows
        result.total_tokens = sum(len(t.split()) for t in texts)
        return result


@pytest.fixture
def make(tmp_path, monkeypatch):
    import voyageai

    monkeypatch.setattr(bicardinal, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(bicardinal, "Mistral", FakeMistral)
    monkeypatch.setattr(voyageai, "Client", FakeVoyage)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)

    def build(voyage_api_key=None, **config):
        settings = {"chunk_size": 128, **config}
        return Bicardinal(
            tmp_path / "data",
            config=Config(**settings),
            openai_api_key="t",
            mistral_api_key="t",
            voyage_api_key=voyage_api_key,
        )

    return build


VOYAGE = {"embed_provider": "voyage", "embed_model": "voyage-4-large", "embed_output_dimension": 64}


def _add(col, filename, text=TEXT):
    if col._config.chunking == "passages":
        chunks = col.passages([text])
        texts = [p.text for p in chunks]
        col.ingest_prepared(filename, texts, texts, passages=chunks, document=text)
    else:
        col.ingest_prepared(filename, [text], [text], document=text)


def test_a_collection_is_opened_with_the_settings_it_was_built_with(make, tmp_path):
    with make(voyage_api_key="k").create("c", chunking="passages", keywords=True, **VOYAGE) as col:
        col.init("build")
        _add(col, "spices.md")
        assert col.finalize() == {}
    record = json.loads((tmp_path / "data" / "c" / "embedding.json").read_text())
    assert record["embed_model"] == "voyage-4-large" and record["chunking"] == "passages"

    engine = make(voyage_api_key="k")  # its own config: the bundled model, windows
    assert engine.settings("c") == {**engine.settings("c"), "chunking": "passages", **VOYAGE}
    with engine.open("c") as col:
        assert col._config.chunking == "passages" and col._embedder.dim == 64
        assert col.search("how is saffron dried", k=1)[0].filename == "spices.md"
        assert col.search_keywords("salt")
        assert col.usage().embeddings  # the Voyage query was billed


def test_the_engine_builds_one_embedder_per_model(make):
    engine = make(voyage_api_key="k")
    engine.create("a", **VOYAGE).close()
    engine.create("b", **VOYAGE).close()
    engine.create("c").close()
    first, second, third = (engine.open(n) for n in "abc")
    assert first._embedder is second._embedder
    assert third._embedder is engine._embedder
    for c in (first, second, third):
        c.close()


def test_a_model_without_its_key_is_unavailable(make):
    make(voyage_api_key="k").create("c", **VOYAGE).close()
    engine = make()
    with pytest.raises(EmbedderUnavailable, match="voyage-4-large.*Voyage API key"):
        engine.open("c")
    with pytest.raises(EmbedderUnavailable):
        make(**VOYAGE)  # an engine whose own model cannot run


def test_unknown_settings_and_old_collections_are_refused(make, tmp_path):
    engine = make()
    with pytest.raises(ValueError, match="summarizer_model"):
        engine.create("c", summarizer_model="x")
    engine.create("c").close()
    (tmp_path / "data" / "c" / "embedding.json").write_text('{"model": "x"}')
    with pytest.raises(SettingsMismatch, match="build it again"):
        engine.open("c")
    engine.delete("c")  # what cannot be opened can still be deleted
    assert engine.list() == []


@pytest.fixture
def interleaved():
    """Threads switch very often, so calls on two threads interleave."""
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(previous)


def test_each_handle_is_billed_for_its_own_queries(make, interleaved):
    engine = make(voyage_api_key="k")
    engine.create("c", **VOYAGE).close()
    handles = [engine.open("c") for _ in range(8)]
    start = threading.Barrier(len(handles))

    def ask(col):
        start.wait()
        for _ in range(200):
            col.embed_query("one two three")

    threads = [threading.Thread(target=ask, args=(c,)) for c in handles]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for c in handles:
        (tally,) = c.usage().embeddings.values()
        assert tally.tokens == 600  # 200 queries of three words, its own only
        c.close()
