from __future__ import annotations

import csv
import datetime as dt
import io
import zipfile
from collections.abc import Iterable
from collections.abc import Iterator

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from ..office.exceptions import ExtractionError
from ..office.types import Modality
from ..services.chunking import chunk_text
from ..services.chunking import count_tokens
from .base import Extractor
from .base import ExtractResult
from .text import decode_text

# How far down a sheet the header row is looked for, past title rows.
_HEADER_SCAN_ROWS = 10


def is_workbook(data: bytes) -> bool:
    """An OOXML workbook, whatever MIME type libmagic gave the zip."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return "xl/workbook.xml" in archive.namelist()
    except zipfile.BadZipFile:
        return False


def looks_like_csv(text: str) -> bool:
    """Delimited text as libmagic reports it, text/plain: at least three
    lines, every one of the opening lines splitting into the same number of
    fields, two or more. Prose with commas does not hold that count."""
    lines = [line for line in text.splitlines()[:50] if line.strip()]
    if len(lines) < 3:
        return False
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines), delimiters=",;\t|")
    except csv.Error:
        return False
    widths = {len(row) for row in csv.reader(lines, dialect)}
    return len(widths) == 1 and widths.pop() >= 2


def _cell_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, dt.datetime):
        if value.time() == dt.time(0):
            return value.date().isoformat()
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, (dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return repr(value)
    return " ".join(str(value).split())  # newlines inside a cell would break a row


def _header_index(rows: list[list[str]]) -> int:
    """The header is the first row as wide as the table, so a title or a
    note above it is skipped: the first of the opening rows that fills at
    least half the widest of them, and is not a title. A title is a row of
    one cell, in the first column, over a table of two or more; a header of
    one label elsewhere, as over a column of row names, is a header."""
    head = rows[:_HEADER_SCAN_ROWS]
    widest = max(sum(1 for v in row if v) for row in head)
    for index, row in enumerate(head):
        filled = [i for i, v in enumerate(row) if v]
        title = widest > 1 and filled == [0]
        if len(filled) * 2 >= widest and not title:
            return index
    return 0


class SheetExtractor(Extractor):
    """Spreadsheets as rows that keep their headers.

    Every segment is a run of consecutive rows of one sheet, sized to fit in
    one chunk, opened by the sheet's name and the rows it covers, with every
    value labelled by its column header::

        [Sheet: Sales] rows 41-52
        Date: 2026-03-12 | Customer: Kaveh Trading | Amount: 4200000

    so a chunk found by search reads on its own. With ``summarize`` off the
    row text is its own description: nothing is sent to a model and the
    extraction costs nothing. With it on, each segment is described by the
    summarizer like any other text.
    """

    modality = Modality.SHEET

    def __init__(self, *, chunk_size: int, summarize: bool = False) -> None:
        self._chunk_size = chunk_size
        self._summarize = summarize

    def extract(self, data: bytes, *, filename: str | None = None) -> ExtractResult:
        if is_workbook(data):
            sheets = self._workbook(data)
        else:
            sheets = [("", self._csv(data))]
        segments: list[str] = []
        tables: dict[str, list[dict]] = {}
        for name, grid in sheets:
            table = _table(grid)
            if table is None:
                continue
            segments.extend(self._pack(name, *table))
            labels, body = table[1], table[2]
            tables[name] = [
                {labels[i]: v for i, v in enumerate(row) if v} for _, row in body
            ]
        return ExtractResult(
            segments=segments,
            modality=self.modality,
            prebuilt_descriptions=None if self._summarize else list(segments),
            # A CSV is its rows; a workbook, its sheets by name, each its rows,
            # every row keyed by the column headers.
            document=tables.get("", []) if not is_workbook(data) else tables,
        )

    # --- reading -----------------------------------------------------------

    def _workbook(self, data: bytes) -> list[tuple[str, list[list[str]]]]:
        try:
            values = load_workbook(io.BytesIO(data), data_only=True)
            formulas = load_workbook(io.BytesIO(data), data_only=False)
        except Exception as e:  # corrupt or encrypted workbook
            raise ExtractionError(f"spreadsheet could not be read: {e}") from e
        out = []
        for sheet in values.worksheets:
            if sheet.sheet_state != "visible":
                continue
            raw = formulas[sheet.title]
            grid = [
                [
                    # A workbook written by a script and never opened in Excel
                    # has no stored result for its formulas; show the formula.
                    _cell_text(v if v is not None else f if _is_formula(f) else None)
                    for v, f in zip(vrow, frow)
                ]
                for vrow, frow in zip(
                    sheet.iter_rows(values_only=True), raw.iter_rows(values_only=True)
                )
            ]
            for merged in sheet.merged_cells.ranges:  # every cell of a merge holds its value
                value = grid[merged.min_row - 1][merged.min_col - 1] if grid else ""
                for r in range(merged.min_row - 1, min(merged.max_row, len(grid))):
                    for c in range(merged.min_col - 1, min(merged.max_col, len(grid[r]))):
                        grid[r][c] = value
            out.append((sheet.title, grid))
        values.close()
        formulas.close()
        return out

    def _csv(self, data: bytes) -> list[list[str]]:
        text = decode_text(data)
        try:
            dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        return [[_cell_text(v) for v in row] for row in csv.reader(io.StringIO(text), dialect)]

    # --- laying out --------------------------------------------------------


    def _pack(
        self,
        name: str,
        above: list[list[str]],
        labels: list[str],
        body: list[tuple[int, list[str]]],
    ) -> Iterator[str]:
        note = " ".join(v for row in above for v in row if v)
        group: list[tuple[int, str]] = []
        used = 0
        for number, row in body:
            line = " | ".join(f"{labels[i]}: {v}" for i, v in enumerate(row) if v)
            cost = count_tokens(line) + 1
            if group and used + cost > self._budget(name, note, group[0][0], number):
                yield self._render(name, note, group)
                group, used = [], 0
            if not group and cost > self._budget(name, note, number, number):
                yield from self._split(name, note, number, line)  # one row wider than a chunk
                continue
            group.append((number, line))
            used += cost
        if group:
            yield self._render(name, note, group)

    def _title(self, name: str, note: str, first: int, last: int) -> str:
        rows = f"row {first}" if first == last else f"rows {first}-{last}"
        title = f"[Sheet: {name}] {rows}" if name else f"[{rows}]"
        return f"{title} {note}" if note else title

    def _budget(self, name: str, note: str, first: int, last: int) -> int:
        return self._chunk_size - count_tokens(self._title(name, note, first, last)) - 1

    def _render(self, name: str, note: str, group: list[tuple[int, str]]) -> str:
        title = self._title(name, note, group[0][0], group[-1][0])
        return "\n".join([title, *(line for _, line in group)])

    def _split(self, name: str, note: str, number: int, line: str) -> Iterable[str]:
        title = self._title(name, note, number, number)
        size = max(1, self._chunk_size - count_tokens(title) - 1)
        for piece in chunk_text(line, chunk_size=size, overlap=0.0):
            yield f"{title}\n{piece}"


def _table(grid: list[list[str]]):
    """A sheet's grid as (rows above the table, column labels, body rows with
    their sheet row numbers), or None for an empty sheet."""
    rows = [(number, row) for number, row in enumerate(grid, 1) if any(row)]
    if not rows:
        return None
    at = _header_index([row for _, row in rows])
    header = rows[at][1]
    width = max(len(row) for _, row in rows)
    labels = _unique(
        [(header[i] if i < len(header) and header[i] else get_column_letter(i + 1)) for i in range(width)]
    )
    above = [row for _, row in rows[:at]]  # a title or note over the table
    body = rows[at + 1 :]
    if not body:  # a sheet that is only a header or only text
        body, labels = rows, [get_column_letter(i + 1) for i in range(width)]
        above = []
    return above, labels, body


def _unique(labels: list[str]) -> list[str]:
    """Column labels with repeats told apart, ``name``, ``name (2)``, so a
    row keyed by them keeps every value."""
    seen: dict[str, int] = {}
    taken = set(labels)
    out = []
    for label in labels:
        if label not in seen:
            seen[label] = 1
            out.append(label)
            continue
        n = seen[label]
        while True:
            n += 1
            candidate = f"{label} ({n})"
            if candidate not in taken:
                break
        seen[label] = n
        taken.add(candidate)
        out.append(candidate)
    return out


def _is_formula(value) -> bool:
    return isinstance(value, str) and value.startswith("=")
