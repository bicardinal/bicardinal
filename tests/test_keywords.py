from __future__ import annotations

import json

import pytest

import bicardinal
from bicardinal import Bicardinal
from bicardinal import Config
from bicardinal import DocumentNotFound
from bicardinal import DocumentNotIndexed
from bicardinal import KeywordsNotEnabled
from bicardinal.text import keywords
from test_e2e import FakeMistral
from test_e2e import FakeOpenAI

FILLER = "The cook stirs the pot slowly until it is thick and smooth. " * 4
SAUCES = f"# Béchamel\n\n{FILLER}Add nutmeg at the end.\n\n# Velouté\n\n{FILLER}Use a white stock.\n"


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr(bicardinal, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(bicardinal, "Mistral", FakeMistral)

    def build(**config):
        settings = {"chunk_size": 128, "chunking": "passages", "keywords": True, **config}
        return Bicardinal(tmp_path / "data", config=Config(**settings), openai_api_key="t", mistral_api_key="t")

    return build


def _add(col, filename, text):
    chunks = col.passages([text])
    texts = [p.text for p in chunks]
    col.ingest_prepared(filename, texts, texts, passages=chunks, document=text)


@pytest.fixture
def col(make):
    c = make().create("c")
    c.init("build")
    _add(c, "sauces.md", SAUCES)
    _add(c, "stocks.md", f"# Stocks\n\n{FILLER}A white stock is made from raw bones.\n")
    assert c.finalize() == {}
    yield c
    c.close()


def test_finds_by_words_with_place_and_headings(col):
    hits = col.search_keywords("nutmeg")
    assert len(hits) == 1
    hit = hits[0]
    assert (hit.filename, hit.headings) == ("sauces.md", ["Béchamel"])
    (segment, start), (_, end) = hit.start, hit.end
    assert segment == 0 and SAUCES[start:end] == hit.raw_text
    chunk = col.read_chunks("sauces.md")[hit.chunk_index]
    assert (chunk.start, chunk.end, chunk.headings) == (hit.start, hit.end, hit.headings)


def test_order_limit_and_files(col):
    hits = col.search_keywords("white stock")
    assert {h.filename for h in hits} == {"sauces.md", "stocks.md"}
    assert [h.score for h in hits] == sorted(h.score for h in hits) and hits[0].score < 0
    assert len(col.search_keywords("white stock", k=1)) == 1
    assert {h.filename for h in col.search_keywords("stock", filenames=["stocks.md"])} == {"stocks.md"}
    assert col.search_keywords("zebra") == [] and col.search_keywords("stock", filenames=[]) == []


def test_spelling_variants_match(col):
    assert col.search_keywords("BECHAMEL")[0].headings == ["Béchamel"]


def test_a_chunk_is_found_by_the_heading_above_it(make):
    with make().create("c") as col:
        col.init("build")
        _add(col, "long.md", "# Hollandaise\n\n" + FILLER * 12)
        col.finalize()
        hits = col.search_keywords("hollandaise", k=50)
        assert len(hits) == len(col.read_chunks("long.md")) > 2
        assert "Hollandaise" not in hits[-1].raw_text


def test_files_it_cannot_search_are_refused(col):
    col.ingest("read.json", json.dumps({"a": "nutmeg"}).encode(), index=False)
    with pytest.raises(DocumentNotFound):
        col.search_keywords("nutmeg", filenames=["missing.md"])
    with pytest.raises(DocumentNotIndexed):
        col.search_keywords("nutmeg", filenames=["read.json"])


def test_a_deleted_file_is_gone_and_its_name_free(col):
    col.delete("sauces.md")
    assert col.search_keywords("nutmeg") == []
    col.init("insert")
    _add(col, "sauces.md", SAUCES)
    assert len(col.search_keywords("nutmeg")) == 1  # before finalize
    assert col.finalize() == {}
    assert len(col.search_keywords("nutmeg")) == 1


def test_a_write_that_failed_is_repaired(col, monkeypatch):
    col.init("insert")
    real, calls = col._documents.put, []

    def broken(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("disk")
        return real(*a, **kw)

    monkeypatch.setattr(col._documents, "put", broken)
    _add(col, "late.md", "# Late\n\nCardamom buns.")
    assert col.finalize() == {}
    assert [h.filename for h in col.search_keywords("cardamom")] == ["late.md"]


def test_the_choice_is_made_when_a_collection_is_created(make):
    make(keywords=False).create("without").close()
    with make(keywords=True).open("without") as col:
        with pytest.raises(KeywordsNotEnabled):
            col.search_keywords("x")
        col.init("build")
        _add(col, "a.md", "Nutmeg.")  # and it works as before
        assert col.finalize() == {} and col.search("nutmeg", k=1)
    with make(keywords=True).create("with") as col:
        col.init("build")
        _add(col, "a.md", "Nutmeg.")
        col.finalize()
    with make(keywords=False).open("with") as col:
        assert len(col.search_keywords("nutmeg")) == 1
        col.delete("a.md")
        assert col.search_keywords("nutmeg") == []
    make().delete("with")
    assert make().list() == ["without"]


def test_ingest_cuts_passages_and_keeps_their_places(make):
    with make().create("c") as col:
        col.init("build")
        col.ingest("sauces.md", SAUCES.encode())
        assert col.finalize() == {}
        chunks = col.read_chunks("sauces.md")
        assert [c.raw_text for c in chunks] == col.chunk([SAUCES]) == [p.text for p in col.passages([SAUCES])]
        assert all(c.start and c.headings for c in chunks)
        assert col.search("nutmeg", k=1)[0].headings


def test_windows_stay_as_they_were(make):
    with make(chunking="windows").create("c") as col:
        col.init("build")
        col.ingest("sauces.md", SAUCES.encode())
        col.finalize()
        (hit, *_) = col.search_keywords("nutmeg")
        assert (hit.start, hit.end, hit.headings, hit.table_header) == (None, None, None, None)
        stored = json.loads(col._payload._store.retrieve([hit.chunk_id])[0])
        assert set(stored) - {"description"} == {"raw_text", "filename", "chunk_index"}


def test_refuses_passages_that_are_not_the_chunks_and_unknown_chunking(make, col):
    with pytest.raises(ValueError):
        col.ingest_prepared("x.md", ["a"], ["a"], passages=col.passages(["b"]))
    with pytest.raises(ValueError):
        make(chunking="sentences").create("bad")


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("خُبْزُ الشَّعِيرِ", "شعير"),
        ("مطبخ ایرانی", "المطبخ الإيراني"),
        ("日本料理の基本", "料理"),
        ("塩を入れる", "塩"),
        ("การทำอาหารไทย", "อาหาร"),
        ("हिन्दी व्यंजन", "व्यंजन"),
        ("第3章 Sauces", "3"),
    ],
)
def test_words_are_matched_in_any_script(make, text, query):
    with make().create("c") as col:
        col.init("build")
        _add(col, "x.md", text)
        _add(col, "y.md", "Knives.")
        col.finalize()
        assert [h.filename for h in col.search_keywords(query)] == ["x.md"]


def test_keywords_are_words_between_spaces():
    assert keywords("The Crème_brûlée, 2nd") == "the creme brulee 2nd"
    assert keywords("والكتاب الف") == "كتاب الف"
    assert keywords("日本語") == "日 本 語 日本 本語"
    assert keywords("日本語", query=True) == "日本 本語"
    assert keywords("塩", query=True) == "塩"


def test_a_stored_chunk_takes_no_more_room_than_its_text(make):
    text = "يوضع الدقيق في وعاء كبير ثم يضاف إليه الماء والملح. " * 4
    with make().create("c") as col:
        col.init("build")
        _add(col, "bread.md", text)
        col.finalize()
        (chunk,) = col.read_chunks("bread.md")
        assert chunk.description == chunk.raw_text == text.strip()
        stored = col._payload._store.retrieve([chunk.chunk_id])[0]
        assert len(stored.encode()) < 1.5 * len(text.encode())


def test_chunks_stored_before_are_read_the_same(make):
    with make().create("c") as col:
        old = {"raw_text": "خبز", "description": "bread", "filename": "a.md", "chunk_index": 0}
        col._payload._store.insert(["x", "y"], [json.dumps(old), json.dumps({**old, "description": "خبز"})])
        first, second = col._payload.get(["x", "y"])
        assert (first.raw_text, first.description, first.start) == ("خبز", "bread", None)
        assert second.description == "خبز"


@pytest.mark.parametrize("chunking", ["passages", "windows"])
def test_ingest_without_summaries_calls_no_model(make, monkeypatch, chunking):
    store = make(summarize=False, sheet_summarize=True, chunking=chunking)

    def called(*a, **kw):
        raise AssertionError("the summarizer was called")

    monkeypatch.setattr(store._summarizer, "describe", called)
    with store.create("c") as c:
        c.init("build")
        for name, data in (("sauces.md", SAUCES.encode()), ("prices.csv", b"Item,Price\nflour,3\nnutmeg,9\n")):
            result = c.ingest(name, data)
            assert result.errors == [] and result.usage.summarizer_input_tokens == 0
        assert c.finalize() == {}
        hits = c.search("nutmeg in a white sauce", k=5)
        assert hits and all(h.description == h.raw_text for h in hits)
