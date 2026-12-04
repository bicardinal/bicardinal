from __future__ import annotations

from io import BytesIO

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from ..office.types import Modality
from .base import Extractor
from .base import ExtractResult


def _iter_blocks(doc):
    # walk body children in document order so tables stay where they belong
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


class DocxExtractor(Extractor):
    modality = Modality.DOCX

    def extract(self, data: bytes, *, filename: str | None = None) -> ExtractResult:
        doc = Document(BytesIO(data))
        parts: list[str] = []
        lines: list[str] = []  # the readable document: headings marked
        for block in _iter_blocks(doc):
            if isinstance(block, Paragraph):
                if block.text.strip():
                    parts.append(block.text)
                    level = _heading_level(block)
                    # Only a heading style makes a heading: any line of the
                    # text that would read as one, or open a code fence that
                    # hides the headings after it, is escaped.
                    text = "\n".join(_escape(line) for line in block.text.split("\n"))
                    lines.append(f"{'#' * level} {text}" if level else text)
            else:  # Table
                for row in block.rows:
                    cells = [c.text.strip() for c in row.cells]
                    line = "\t".join(cells).strip()
                    if line:
                        parts.append(line)
                        lines.append(_table_row(row))
        return ExtractResult(
            segments=["\n".join(parts)],
            modality=self.modality,
            document="\n".join(lines),
        )


def _escape(line: str) -> str:
    stripped = line.lstrip()
    if stripped.startswith(("#", "```", "~~~")):
        return line[: len(line) - len(stripped)] + "\\" + stripped
    return line


def _table_row(row) -> str:
    """One table row as one line, ``| a | b |``: a merged cell, which
    python-docx repeats for every column it spans, written once; line
    breaks inside a cell turned into spaces; pipes escaped."""
    cells, seen = [], set()
    for cell in row.cells:
        if id(cell._tc) in seen:
            continue
        seen.add(id(cell._tc))
        cells.append(" ".join(cell.text.split()).replace("|", "\\|"))
    return "| " + " | ".join(cells) + " |"


def _heading_level(paragraph) -> int:
    """1-6 for a paragraph styled as a heading, 0 otherwise."""
    name = (paragraph.style.name if paragraph.style is not None else "") or ""
    if name == "Title":
        return 1
    if name.startswith("Heading "):
        try:
            return max(1, min(6, int(name.split()[1])))
        except ValueError:
            return 0
    return 0
