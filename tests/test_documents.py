from __future__ import annotations

import io
import json

import pytest

import bicardinal
from bicardinal import Bicardinal
from bicardinal import Config
from bicardinal import DocumentNotFound
from bicardinal import DocumentNotIndexed
from bicardinal import DocumentNotReadable
from bicardinal import DuplicateDocument
from bicardinal import join_documents
from test_e2e import FakeMistral
from test_e2e import FakeOpenAI
from test_e2e import _BatchOcr
from test_e2e import _pdf

MANUAL = {
    "chapters": [{"title": "Knives", "start": 1}, {"title": "Reduce the Sodium", "start": 254}],
    "pages": [{"index": i, "markdown": f"page {i} text"} for i in range(30)],
}
MANUAL["pages"][12]["markdown"] = "Season with herbs instead of salt to cut sodium."


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(bicardinal, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(bicardinal, "Mistral", FakeMistral)
    return Bicardinal(
        tmp_path / "data",
        config=Config(chunk_size=128, overlap=0.1),
        openai_api_key="test",
        mistral_api_key="test",
    )


def _add_both(col):
    """manual.json read-only, notes.md indexed."""
    col.ingest("manual.json", json.dumps(MANUAL).encode(), index=False)
    col.init("build")
    col.ingest("notes.md", b"# Shipping\nWe ship in 3 days.\n# Returns\nWithin 30 days.\n")
    assert col.finalize() == {}


# --- adding without indexing ---------------------------------------------------------


def test_a_file_added_without_indexing_costs_nothing_and_needs_no_finalize(store):
    col = store.create("c")
    added = col.ingest("manual.json", json.dumps(MANUAL).encode(), index=False)
    assert added.n_chunks == 0
    assert added.usage.summarizer_input_tokens == 0 and added.usage.embedding_tokens == 0
    info = col.info("manual.json")
    assert (info.modality, info.indexed, info.readable, info.n_chunks) == ("text", False, True, 0)
    assert col.read("manual.json", [["chapters", 1, "title"]]).values[0][1] == "Reduce the Sodium"
    col.close()


def test_documents_lists_both_kinds_in_order(store):
    col = store.create("c")
    _add_both(col)
    listed = [(d.filename, d.indexed, d.readable) for d in col.documents()]
    assert listed == [("manual.json", False, True), ("notes.md", True, True)]
    assert col.status().n_files == 2
    col.close()


def test_search_skips_an_unindexed_file_and_scoped_search_refuses_it(store):
    col = store.create("c")
    _add_both(col)
    assert {h.filename for h in col.search("sodium salt herbs", k=5)} == {"notes.md"}
    with pytest.raises(DocumentNotIndexed):
        col.search_in_files("sodium", "manual.json")
    with pytest.raises(DocumentNotIndexed):
        col.search_in_files("sodium", ["notes.md", "manual.json"])
    assert col.most_similar_files("shipping", k=5)[0].filename == "notes.md"
    col.close()


def test_a_collection_of_only_unindexed_files_searches_empty_and_indexes_later(store):
    col = store.create("c")
    col.ingest("manual.json", json.dumps(MANUAL).encode(), index=False)
    assert col.search("sodium") == [] and col.most_similar_files("sodium") == []
    col.init("insert")  # what a caller asks once the collection has files
    col.ingest("notes.md", b"Knives must be kept sharp.")
    assert col.finalize() == {}
    assert col.search("knives sharp", k=1)[0].filename == "notes.md"
    col.close()


def test_names_stay_unique_across_both_kinds(store):
    col = store.create("c")
    _add_both(col)
    with pytest.raises(DuplicateDocument):
        col.ingest("notes.md", b"again", index=False)
    col.init("insert")
    with pytest.raises(DuplicateDocument):
        col.ingest("manual.json", b"again")
    col.finalize()
    col.close()


def test_documents_survive_reopening_and_go_with_delete(store):
    col = store.create("c")
    _add_both(col)
    col.close()
    col = store.open("c")
    assert col.read("notes.md", [[{"lines": [2, 4]}]]).values[0][1] == "# Returns\nWithin 30 days."
    col.delete("manual.json")
    with pytest.raises(DocumentNotFound):
        col.read("manual.json")
    col.ingest("manual.json", b'{"second": true}', index=False)  # the name is free again
    assert col.document("manual.json") == {"second": True}
    col.close()


# --- reading through the collection -----------------------------------------------------


def test_outline_read_grep_and_query(store):
    col = store.create("c")
    _add_both(col)
    assert "pages: [30 × {index: int, markdown: text}]" in col.outline("manual.json")
    assert "Shipping (line 0); Returns (line 2)" in col.outline("notes.md")

    both = col.grep("sodium|30 days", ignore_case=True)
    assert "manual.json: chapters[1].title: Reduce the Sodium" in both.text
    assert "manual.json: pages[12].markdown: Season with herbs" in both.text
    assert "notes.md: line 3: Within 30 days." in both.text
    one = col.grep("sodium", ["manual.json"])
    assert one.text.splitlines()[1] == "pages[12].markdown: Season with herbs instead of salt to cut sodium."

    found = col.query("manual.json", '[.pages[] | select(.markdown | test("sodium")) | .index]')
    assert json.loads(found.text) == [12]
    col.close()


# --- every type's document ---------------------------------------------------------------


def _document(store, filename, data):
    col = store.create(filename.replace(".", "_"))
    col.ingest(filename, data, index=False)
    document = col.document(filename)
    modality = col.info(filename).modality
    col.close()
    return modality, document


def test_text_json_and_json_lines(store):
    assert _document(store, "a.txt", b"plain words\nsecond line") == ("text", "plain words\nsecond line")
    assert _document(store, "b.json", b'{"a": [1, 2]}') == ("text", {"a": [1, 2]})
    assert _document(store, "c.jsonl", b'{"a": 1}\n{"a": 2}\n') == ("text", [{"a": 1}, {"a": 2}])
    assert _document(store, "d.txt", b"[not json, but brackets") == ("text", "[not json, but brackets")


def test_a_csv_and_a_workbook_are_rows_keyed_by_header(store):
    modality, rows = _document(store, "people.csv", b"name,city\nAli,Tehran\nSara,Shiraz\n")
    assert modality == "sheet" and rows == [{"name": "Ali", "city": "Tehran"}, {"name": "Sara", "city": "Shiraz"}]

    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Stock"
    ws.append(["Monthly stock"])
    ws.append(["Item", "Count"])
    ws.append(["bolt", 3])
    ws.append(["nut", None])
    wb.create_sheet("Empty")
    out = io.BytesIO()
    wb.save(out)
    modality, sheets = _document(store, "stock.xlsx", out.getvalue())
    assert sheets == {"Stock": [{"Item": "bolt", "Count": "3"}, {"Item": "nut"}]}


def test_a_docx_keeps_its_headings_and_tables(store):
    from docx import Document

    doc = Document()
    doc.add_heading("Safety", level=1)
    doc.add_paragraph("Keep knives sharp.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Knife"
    table.rows[0].cells[1].text = "Chef"
    out = io.BytesIO()
    doc.save(out)
    modality, text = _document(store, "safety.docx", out.getvalue())
    assert modality == "docx"
    assert text == "# Safety\nKeep knives sharp.\n| Knife | Chef |"


def test_a_pdf_is_its_pages_whole_or_from_batches(tmp_path, monkeypatch):
    class BatchMistral:
        def __init__(self, *a, **kw):
            self.ocr = _BatchOcr()

    monkeypatch.setattr(bicardinal, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(bicardinal, "Mistral", BatchMistral)
    store = Bicardinal(tmp_path / "d", config=Config(chunk_size=128, overlap=0.1), openai_api_key="t", mistral_api_key="t")
    store._router._extractors[bicardinal.Modality.PDF]._max_pages = 2
    data = _pdf(5)

    col = store.create("c")
    col.ingest("whole.pdf", data, index=False)
    assert col.document("whole.pdf") == {"pages": ["page text 1", "page text 2", "page text 3"]}

    batches = list(store.extract_batches(data))
    assert [b.document for b in batches] == [{"pages": ["page text 4"]}, {"pages": ["page text 5"]}, {"pages": ["page text 6"]}]
    assert {b.modality for b in batches} == {bicardinal.Modality.PDF}
    document = join_documents([b.document for b in batches])
    assert document == {"pages": ["page text 4", "page text 5", "page text 6"]}

    segments = [s for b in batches for s in b.segments]
    chunks = col.chunk(segments)
    descriptions, _, _ = col.describe(chunks)
    col.init("insert")
    col.ingest_prepared("staged.pdf", chunks, descriptions, document=document, modality="pdf")
    assert col.finalize() == {}
    info = col.info("staged.pdf")
    assert (info.modality, info.indexed, info.readable) == ("pdf", True, True)
    assert col.read("staged.pdf", [["pages", -1]]).values[0][1] == "page text 6"

    col.add_document("added.pdf", document, modality="pdf")
    assert col.info("added.pdf").indexed is False
    col.close()


def test_an_image_is_its_text_and_description():
    from bicardinal.extractors.image import ImageExtractor

    class Vision:
        def create(self, **kw):
            body = json.dumps({"description": "A price list on a wall.", "transcription": "Tea 2.00"})
            usage = type("U", (), {"input_tokens": 90, "output_tokens": 12})()
            return type("R", (), {"output_text": body, "usage": usage})()

    client = type("C", (), {"responses": Vision()})()
    result = ImageExtractor(client).extract(b"\x89PNG\r\n\x1a\n")
    assert result.document == {"text": "Tea 2.00", "description": "A price list on a wall."}


def test_audio_is_its_pieces_timed(monkeypatch):
    import bicardinal.extractors.audio as audio

    monkeypatch.setattr(
        audio, "split_audio", lambda data, **kw: ([(b"a", "a.mp3", 600.0), (b"b", "b.mp3", 125.4)], 725.4)
    )
    said = iter(["  first part ", "second part"])

    class Transcriptions:
        def create(self, **kw):
            return type("T", (), {"text": next(said)})()

    client = type("C", (), {"audio": type("A", (), {"transcriptions": Transcriptions()})()})()
    result = audio.AudioExtractor(client).extract(b"ID3")
    assert result.document == {
        "segments": [
            {"start": 0, "end": 600, "text": "first part"},
            {"start": 600, "end": 725, "text": "second part"},
        ]
    }


def test_join_documents_refuses_what_is_not_page_batches():
    assert join_documents([None, "text"]) == "text"
    with pytest.raises(ValueError):
        join_documents([{"a": 1}, {"b": 2}])


# --- found by testing ------------------------------------------------------------------


def test_a_document_that_cannot_be_kept_fails_before_anything_is_written(store):
    import decimal

    col = store.create("c")
    col.init("build")
    chunks = col.chunk(["rockets fly high"])
    descriptions, _, _ = col.describe(chunks)
    with pytest.raises(ValueError):
        col.ingest_prepared("g.md", chunks, descriptions, document={"price": decimal.Decimal("1.5")})
    col.ingest("ok.md", b"boats float")
    assert col.finalize() == {}
    assert {h.filename for h in col.search("rockets fly", k=5)} == {"ok.md"}
    col.init("insert")
    col.ingest_prepared("g.md", chunks, descriptions, document={"price": 1.5})  # the name is free
    assert col.finalize() == {}
    col.close()


def test_a_second_handle_sees_changes_at_once(store):
    first = store.create("c")
    first.ingest("a.json", b'{"k": 1}', index=False)
    assert first.document("a.json") == {"k": 1}
    second = store.open("c")
    second.delete("a.json")
    second.ingest("a.json", b'{"k": 2}', index=False)
    assert first.document("a.json") == {"k": 2}
    first.document("a.json")["k"] = 3  # a copy: changing it changes nothing stored
    assert first.read("a.json", "/k").values[0][1] == 2
    first.close()
    second.close()


def test_names_are_checked_before_anything_is_written(store):
    col = store.create("c")
    for bad in ("", "$__files__$"):
        with pytest.raises(ValueError):
            col.ingest(bad, b"x", index=False)
    with pytest.raises(ValueError):
        col.add_document("a.json", None)
    with pytest.raises(ValueError, match="unknown modality"):
        col.add_document("a.json", {"a": 1}, modality="banana")
    assert col.documents() == []
    col.close()


def test_grep_takes_one_name_and_reports_every_unknown_one(store):
    col = store.create("c")
    _add_both(col)
    assert "1 matching line" in col.grep("Returns", "notes.md").text
    with pytest.raises(DocumentNotFound, match="x.md, y.md"):
        col.grep("a", ["x.md", "notes.md", "y.md"])
    col.close()


def test_json_lines_by_name_and_deep_json_as_text(store):
    assert _document(store, "one.jsonl", b'{"a": 1}\n')[1] == [{"a": 1}]
    assert _document(store, "n.json", b"42")[1] == 42
    assert _document(store, "refs.md", b"[1]\n[2]\n")[1] == "[1]\n[2]\n"
    deep = b"[" * 500 + b"]" * 500
    assert _document(store, "deep.json", deep)[1] == deep.decode()


def test_sheet_headers_with_a_blank_cell_or_repeats():
    from bicardinal.extractors.sheet import SheetExtractor

    rows = SheetExtractor(chunk_size=128).extract(b",Value\nA,1\nB,2\n").document
    assert rows == [{"A": "A", "Value": "1"}, {"A": "B", "Value": "2"}]
    rows = SheetExtractor(chunk_size=128).extract(b"name,name,age\nali,reza,3\n").document
    assert rows == [{"name": "ali", "name (2)": "reza", "age": "3"}]


def test_a_docx_table_row_stays_one_line():
    from docx import Document

    doc = Document()
    doc.add_paragraph("# not a heading")
    table = doc.add_table(rows=1, cols=3)
    a, b, c = table.rows[0].cells
    a.merge(b)
    a.text = "merged\ncell"
    c.text = "a|b"
    out = io.BytesIO()
    doc.save(out)
    from bicardinal.extractors.docx import DocxExtractor

    assert DocxExtractor().extract(out.getvalue()).document == "\\# not a heading\n| merged cell | a\\|b |"


# --- found by the final audit ---------------------------------------------------------


def test_json_lines_split_on_newlines_only_and_json_null_stays_text(store):
    sep = json.dumps({"a": "x\u2028y"}, ensure_ascii=False) + "\n" + '{"b": 2}'
    assert _document(store, "sep.jsonl", sep.encode())[1] == [{"a": "x\u2028y"}, {"b": 2}]
    assert _document(store, "null.json", b"null")[1] == "null"
    assert _document(store, "surr.json", b'{"a": "\\ud800"}')[1] == '{"a": "\\ud800"}'


def test_a_lone_surrogate_in_json_leaves_no_ghost(store):
    col = store.create("c")
    col.init("build")
    col.ingest("surr.json", b'{"a": "\\ud800 hello world"}')
    assert col.finalize() == {}
    assert col.info("surr.json").readable
    assert col.search("hello world", k=1)[0].filename == "surr.json"
    col.delete("surr.json")
    assert col.search("hello world") == []
    col.close()


def test_no_line_of_a_docx_paragraph_becomes_a_heading_or_a_fence():
    from docx import Document

    from bicardinal.extractors.docx import DocxExtractor

    doc = Document()
    doc.add_heading("Real", level=1)
    para = doc.add_paragraph("body line")
    para.add_run().add_break()
    para.add_run("# Injected heading")
    fence = doc.add_paragraph("x")
    fence.add_run().add_break()
    fence.add_run("```")
    doc.add_heading("After the fence", level=2)
    out = io.BytesIO()
    doc.save(out)
    text = DocxExtractor().extract(out.getvalue()).document
    from bicardinal import reader

    assert reader.outline(text).endswith("headings: Real (line 0); After the fence (line 5)")
