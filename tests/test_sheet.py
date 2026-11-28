from __future__ import annotations

import datetime as dt
import io

import pytest
from openpyxl import Workbook

import bicardinal
from bicardinal import Bicardinal
from bicardinal import Config
from bicardinal import ExtractionError
from bicardinal import Modality
from bicardinal.extractors.router import Router
from bicardinal.extractors.sheet import SheetExtractor
from bicardinal.services.chunking import count_tokens

from test_e2e import FakeMistral
from test_e2e import FakeOpenAI


def _store(tmp_path, monkeypatch, **config):
    monkeypatch.setattr(bicardinal, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(bicardinal, "Mistral", FakeMistral)
    return Bicardinal(
        tmp_path / "data",
        config=Config(chunk_size=128, overlap=0.1, **config),
        openai_api_key="test",
        mistral_api_key="test",
    )


def _xlsx(build) -> bytes:
    wb = Workbook()
    build(wb)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def _sales(wb):
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Quarterly sales report"])
    ws.append([])
    ws.append(["Date", "Customer", "Amount", "Status"])
    for i in range(40):
        ws.append([dt.datetime(2026, 3, 1 + i % 28), f"Customer {i}", 4_200_000.0 + i, "paid"])


SALES = _xlsx(_sales)


def test_a_workbook_is_detected_as_a_sheet():
    assert Router({}).detect(SALES)[0] is Modality.SHEET


@pytest.mark.parametrize(
    "text",
    [b"a,b\n1,2\n3,4\n", "name;city\nAli;Tehran\nSara;Shiraz\n".encode(), b"x\ty\n1\t2\n3\t4\n"],
)
def test_delimited_text_is_a_sheet(text):
    assert Router({}).detect(text)[0] is Modality.SHEET


@pytest.mark.parametrize(
    "text",
    [
        b"Hello, world. This is prose, with commas.\nAnother line.\nA third, then, more.\n",
        b"one line, with a comma\n",
        b"no delimiters\nat all\nhere\n",
    ],
)
def test_prose_stays_text(text):
    assert Router({}).detect(text)[0] is Modality.TEXT


def test_every_row_carries_its_headers_and_fits_a_chunk():
    result = SheetExtractor(chunk_size=128).extract(SALES)
    assert len(result.segments) > 1
    first = result.segments[0]
    assert first.startswith("[Sheet: Sales] rows 4-")
    assert "Quarterly sales report" in first.splitlines()[0]  # the title rides along
    assert "Date: 2026-03-01 | Customer: Customer 0 | Amount: 4200000 | Status: paid" in first
    assert all(count_tokens(s) <= 128 for s in result.segments)
    rows = [line for s in result.segments for line in s.splitlines()[1:]]
    assert len(rows) == 40  # every row once, none split


def test_rows_are_their_own_descriptions_unless_summarized():
    off = SheetExtractor(chunk_size=128).extract(SALES)
    assert off.prebuilt_descriptions == off.segments
    on = SheetExtractor(chunk_size=128, summarize=True).extract(SALES)
    assert on.prebuilt_descriptions is None and on.segments == off.segments


def test_hidden_sheets_merges_formulas_and_blank_headers():
    def build(wb):
        ws = wb.active
        ws.title = "Stock"
        ws.append(["Item", "Group", None, "Total"])
        ws.append(["bolt", "hardware", 3, "=C2*2"])
        ws.append(["nut", None, 5, "=C3*2"])
        ws.merge_cells("B2:B3")
        hidden = wb.create_sheet("Secret")
        hidden.append(["password", "hunter2"])
        hidden.sheet_state = "hidden"

    (segment,) = SheetExtractor(chunk_size=128).extract(_xlsx(build)).segments
    assert "Secret" not in segment and "hunter2" not in segment
    assert "Item: nut | Group: hardware | C: 5 | Total: =C3*2" in segment


def test_a_row_wider_than_a_chunk_is_split_under_its_title():
    def build(wb):
        ws = wb.active
        ws.append([f"h{i}" for i in range(60)])
        ws.append([f"value number {i}" for i in range(60)])

    segments = SheetExtractor(chunk_size=64).extract(_xlsx(build)).segments
    assert len(segments) > 1
    assert all(s.startswith("[Sheet: Sheet] row 2\n") for s in segments)
    assert all(count_tokens(s) <= 64 for s in segments)


def test_csv_rows_are_labelled():
    data = "name,city\nAli,Tehran\nSara,Shiraz\n".encode()
    (segment,) = SheetExtractor(chunk_size=128).extract(data).segments
    assert segment == "[rows 2-3]\nname: Ali | city: Tehran\nname: Sara | city: Shiraz"


def test_a_broken_workbook_raises_extraction_error():
    broken = io.BytesIO()
    import zipfile

    with zipfile.ZipFile(broken, "w") as z:
        z.writestr("xl/workbook.xml", "not xml")
    with pytest.raises(ExtractionError):
        SheetExtractor(chunk_size=128).extract(broken.getvalue())


def test_a_sheet_ingests_free_by_default_and_is_searchable(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    col = store.create("sheets")
    col.init("build")
    added = col.ingest("sales.xlsx", SALES)
    assert col.finalize() == {}
    assert added.n_chunks > 1
    assert added.usage.summarizer_input_tokens == 0  # no model was called
    hit = col.search("Customer 17", k=1)[0]
    assert hit.filename == "sales.xlsx" and "Customer 17" in hit.raw_text
    col.close()


def test_summarizing_a_sheet_calls_the_summarizer(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, sheet_summarize=True)
    col = store.create("sheets")
    col.init("build")
    added = col.ingest("sales.xlsx", SALES)
    assert added.usage.summarizer_input_tokens > 0
    plain = SheetExtractor(chunk_size=128).extract(SALES)
    assert added.n_chunks == len(plain.segments)  # chunking kept the row groups whole
    col.close()


def test_a_sheet_is_one_batch_with_its_descriptions(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    (batch,) = store.extract_batches(SALES)
    assert batch.total == 1 and batch.descriptions == batch.segments
