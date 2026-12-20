"""Cut a document into passages: stretches of its text, exactly as written,
that a reader can make sense of on their own.

All it relies on is that the text has words and an order. Headings, blank
lines, lists, tables and punctuation only make some places better to cut than
others. Every place has a cost, and the cheapest set of cuts that keeps the
passages within size wins.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from dataclasses import field

from .chunking import _tokenizer

# What a cut costs, against up to 1 for a passage that is far too short.
_HEADING = 0.0  # before a heading
_TITLE = 0.1  # before a line that looks like one
_BLANK = 0.2  # at a blank line
_LINE = 0.3  # at a line break after a finished sentence
_ITEM = 0.4  # between list items
_ROW = 0.6  # between table rows
_SENTENCE = 0.7
_WRAP = 1.2  # at a line break inside a sentence: maybe only the page's width
_CLAUSE = 1.5
_WORD = 3.0
_NEVER = 20.0  # between a heading, or a table's header, and what it heads

_MARKED = re.compile(r"\s{0,3}(#{1,6})\s+(.*?)[\s#]*$")
_ROW_LINE = re.compile(r"\s*\|.*\|\s*$")
_RULE_LINE = re.compile(r"\s*\|[\s:|-]*-[\s:|-]*\|\s*$")
_ITEM_LINE = re.compile(r"\s*(?:[-*+•▪◦–]|\(?\w{1,3}[.)])\s+\S")
_CLOSERS = "\"'»”’)\\]}*_"
# The end of a sentence, perhaps with a note number after it.
_ENDS = re.compile(rf"[.!?؟۔…。！？।॥][{_CLOSERS}\s(\[\d]*$")
# A full stop after a number or a single letter is seldom the end of one.
_SENTENCE_END = re.compile(
    rf"(?:(?<=[^\W\d]{{2}})|(?<=[{_CLOSERS}]))[.!?؟۔…।॥]+[{_CLOSERS}]*\s+|[。！？]+[」』”）]*"
)
_CLAUSE_END = re.compile(r"[,;:،؛、，；：]\s*")
_SPACE = re.compile(r"\s+")
_LETTER = re.compile(r"[^\W\d_]")

_TITLE_WORDS = 12
_MAX_HEADINGS = 3
_GUESSED = 7  # the level of a line that looks like a title, under any marked one
_GUESS_LASTS = 3  # passages; a later title may have gone unnoticed


@dataclass
class Passage:
    """A stretch of a document. ``start`` and ``end`` say where it is: the
    segment, such as the page, and the character in it."""

    text: str
    start: tuple[int, int]
    end: tuple[int, int]
    headings: list[str] = field(default_factory=list)  # what it is under, outermost first
    table_header: str | None = None  # of the table it starts in the middle of


@dataclass
class _Piece:
    """The smallest stretch that is never cut."""

    start: int
    end: int
    cost: float  # of cutting just before it
    size: int = 0
    heading: tuple[int, str] | None = None  # level and text
    table_header: str | None = None


@dataclass
class _Line:
    start: int
    end: int  # without the line break
    text: str
    blank_before: bool
    kind: str = "text"


def split_passages(segments: list[str], *, max_size: int, target_size: int | None = None) -> list[Passage]:
    """Cut ``segments``, the pages or other parts of one document in order,
    into passages of at most ``max_size`` tokens and around ``target_size``
    (by default six tenths of it). A passage may run from one segment into
    the next. Put together, the passages are the whole text but for the
    space between them."""
    target = target_size if target_size is not None else max(1, round(max_size * 0.6))
    if not 0 < target <= max_size:
        raise ValueError("sizes must satisfy 0 < target_size <= max_size")
    text = "\n".join(segments)
    starts, at = [], 0
    for segment in segments:
        starts.append(at)
        at += len(segment) + 1

    pieces = _pieces(text, max_size)
    if not pieces:
        return []

    def place(position: int) -> tuple[int, int]:
        i = bisect_right(starts, position) - 1
        return i, position - starts[i]

    out: list[Passage] = []
    above: list[tuple[int, str, int]] = []  # level, text and passage of each heading in force
    follows_heading = False
    for number, (first, last) in enumerate(_best_cuts(pieces, target, max_size)):
        above = [h for h in above if h[0] < _GUESSED or number - h[2] < _GUESS_LASTS]
        headings = None
        for piece in pieces[first:last]:
            if piece.heading is not None:
                level, title = piece.heading
                # Two in a row at one level are a title in two lines, or in
                # two languages: the second does not end the first.
                above = [h for h in above if h[0] < level or (follows_heading and h[0] == level)]
                above.append((level, title, number))
                follows_heading = True
                continue
            follows_heading = False
            if headings is None:  # those that come first head the passage too
                headings = _titles(above)
        start, end = pieces[first].start, pieces[last - 1].end
        last_segment, last_char = place(end - 1)
        out.append(
            Passage(
                text[start:end],
                place(start),
                (last_segment, last_char + 1),
                headings if headings is not None else _titles(above),
                pieces[first].table_header,
            )
        )
    return out


def _titles(above: list[tuple[int, str, int]]) -> list[str]:
    return [title for _, title, _ in above[-_MAX_HEADINGS:]]


def _best_cuts(pieces: list[_Piece], target: int, most: int) -> list[tuple[int, int]]:
    """The ranges of pieces that cost least in all: each cut by where it
    falls, each passage by how far it is from the target size."""
    n = len(pieces)
    sizes = [p.size for p in pieces]
    best = [0.0] + [float("inf")] * n
    came_from = [0] * (n + 1)
    room = max(1, most - target)
    for end in range(1, n + 1):
        size = 0
        for start in range(end - 1, -1, -1):
            size += sizes[start]
            if size > most and start < end - 1:
                break
            off = (target - size) / target if size < target else 0.5 * (size - target) / room
            cost = best[start] + off * off + (pieces[start].cost if start else 0.0)
            if cost < best[end]:
                best[end], came_from[end] = cost, start
    ranges = []
    end = n
    while end:
        ranges.append((came_from[end], end))
        end = came_from[end]
    return ranges[::-1]


def _lines(text: str) -> list[_Line]:
    lines, at, blank = [], 0, False
    for raw in text.split("\n"):
        if raw.strip():
            lines.append(_Line(at, at + len(raw.rstrip()), raw.strip(), blank))
            blank = False
        else:
            blank = True
        at += len(raw) + 1
    for line in lines:
        if _MARKED.match(line.text) and _LETTER.search(line.text):
            line.kind = "heading"
        elif _RULE_LINE.match(line.text):
            line.kind = "rule"
        elif _ROW_LINE.match(line.text):
            line.kind = "row"
        elif _ITEM_LINE.match(line.text):
            line.kind = "item"
    for before, line, after in zip([None, *lines], lines, [*lines[1:], None]):
        if line.kind == "text" and _looks_like_title(before, line, after):
            line.kind = "title"
    return lines


def _looks_like_title(before: _Line | None, line: _Line, after: _Line | None) -> bool:
    """A short unfinished line on its own, followed by running text. Short
    lines followed by short lines are a list or a poem."""
    if after is None or after.kind != "text" or _ENDS.search(line.text):
        return False
    if line.text.startswith("(") or _SENTENCE_END.search(line.text):
        return False  # a reference for what came before, or several sentences
    if len(line.text.split()) > _TITLE_WORDS or not _LETTER.search(line.text):
        return False
    if len(after.text) < 3 * len(line.text) or len(after.text.split()) < _TITLE_WORDS:
        return False
    return before is None or line.blank_before or before.kind != "text" or bool(_ENDS.search(before.text))


def _cost_between(a: _Line, b: _Line) -> float:
    if a.kind in ("heading", "title") or b.kind == "rule" or a.kind == "rule":
        return _NEVER
    if b.kind == "heading":
        return _HEADING
    if b.kind == "title":
        return _TITLE
    if a.kind == "row" and b.kind == "row":
        return _ROW
    leads_on = 0.5 if a.text.endswith((":", "：")) else 0.0
    if b.kind == "item" and a.kind == "item":
        return _ITEM
    if b.blank_before:
        return _BLANK + leads_on
    if _ENDS.search(a.text) or a.kind == "row" or b.kind in ("item", "row"):
        return _LINE + leads_on
    return _WRAP


def _pieces(text: str, most: int) -> list[_Piece]:
    pieces: list[_Piece] = []
    previous = header = None
    for line in _lines(text):
        if line.kind == "rule" and previous is not None and previous.kind == "row":
            header = previous.text
        elif line.kind not in ("row", "rule"):
            header = None
        cost = _cost_between(previous, line) if previous is not None else 0.0
        heading = None
        if line.kind == "heading":
            marks, title = _MARKED.match(line.text).groups()
            heading = (len(marks), title)
        elif line.kind == "title":
            heading = (_GUESSED, line.text)
        begin = line.end - len(text[line.start:line.end].lstrip())
        whole = heading is not None or line.kind in ("row", "rule")
        spans = [(begin, line.end)] if whole else _split(text, begin, line.end, _SENTENCE_END)
        for i, (start, end) in enumerate(spans):
            pieces.append(_Piece(start, end, cost if i == 0 else _SENTENCE, 0, heading, header))
        previous = line
    sizes = _sizes([text[p.start:p.end] for p in pieces])
    out = []
    for piece, size in zip(pieces, sizes):
        piece.size = size
        out.extend(_smaller(text, piece, most) if size > most else [piece])
    return out


def _smaller(text: str, piece: _Piece, most: int) -> list[_Piece]:
    """A piece too long for a passage, cut at commas, then words, then
    anywhere, into parts small enough to leave a choice of where to stop."""
    part = max(1, most // 4)
    parts = [(piece.start, piece.end, piece.cost)]
    for pattern, cost in ((_CLAUSE_END, _CLAUSE), (_SPACE, _WORD), (None, _WORD)):
        sizes = _sizes([text[s:e] for s, e, _ in parts])
        longer = []
        for (start, end, before), size in zip(parts, sizes):
            if size <= part:
                longer.append((start, end, before))
                continue
            if pattern is not None:
                spans = _split(text, start, end, pattern)
            else:  # no token is empty, so this many characters always fit
                spans = [(i, min(i + part, end)) for i in range(start, end, part)]
            longer.extend((s, e, before if i == 0 else cost) for i, (s, e) in enumerate(spans))
        parts = longer
    sizes = _sizes([text[s:e] for s, e, _ in parts])
    return [_Piece(s, e, c, size, None, piece.table_header) for (s, e, c), size in zip(parts, sizes)]


def _split(text: str, start: int, end: int, pattern: re.Pattern) -> list[tuple[int, int]]:
    """The stretches of ``text[start:end]`` that each end with ``pattern``."""
    spans, at = [], start
    for match in pattern.finditer(text, start, end):
        if match.end() >= end:
            break
        if match.end() > at:
            spans.append((at, match.end()))
            at = match.end()
    if at < end:
        spans.append((at, end))
    return spans


def _sizes(texts: list[str]) -> list[int]:
    # The tokenizer gives up on a very long word and counts it as one token,
    # which an embedding model will not, so length sets a floor.
    encoded = _tokenizer.encode_batch(texts, add_special_tokens=False)
    return [max(len(e.ids), len(text) // 8) for e, text in zip(encoded, texts)]
