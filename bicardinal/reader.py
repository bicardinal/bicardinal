"""Exact reading of a document: its outline, and read, grep and query.

A document is a tree of plain JSON values: a JSON file's own tree, a PDF's
pages, a sheet's rows, or a text as one string. Nothing here calls a model
or an index. Every answer is text meant for a reader with a budget, a model
above all: it is bounded in tokens, and wherever something was left out it
says so and says how to ask for the rest.

A path is a list of steps from the top of the document:

- ``"key"`` an object's key; ``3`` a list's item, negative from the end
- ``"*"`` every key or item; ``[10, 20]`` items 10 to 19 of a list
- ``{"chars": [0, 500]}`` and ``{"lines": [10, 30]}`` a slice of a text
- ``{"key": "*"}`` a key taken literally, whatever it looks like

or a JSON Pointer string, such as ``"/pages/39/markdown"``. Lists, lines and
characters count from 0, and a range ends before its end.
"""

from __future__ import annotations

import importlib.machinery
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any

import re2

from .office.exceptions import QueryError
from .services.chunking import count_tokens as _bicardinal_tokens

TokenCounter = Callable[[str], int]

DEFAULT_LIMIT = 8000  # tokens in one answer
MIN_LIMIT = 100  # below this not even a note on what was left out fits
DEFAULT_MAX_ITEMS = 50  # items of a list, keys of an object, values a path matches
MAX_GREP_COUNT = 10_000  # matching lines counted past those asked for
MAX_DEPTH = 100  # levels of nesting a document may have

MAX_PATHS = 100  # paths in one read
MAX_MATCHES = 1000  # lines one grep may show
CHARS_PER_TOKEN = 8  # no answer is counted at fewer tokens than chars / 8
_PATTERN_SIZE = 30_000  # RE2 program size; past it a pattern can take minutes
_PATTERN_MEMORY = 64 << 20  # RE2's DFA budget, so it rarely falls back to its NFA
_MATCH_CHARS = 200  # of one match shown in a grep line
_LABEL_CHARS = 80  # of a path or a key quoted in a note
_NOTE_RESERVE = 80  # tokens kept for the notes while blocks are fitted

_OUTLINE_KEYS = 12
_OUTLINE_DEPTH = 3
_OUTLINE_SAMPLE = 20
_OUTLINE_HEADINGS = 30
_OUTLINE_CHARS = 4000


def _counter(count_tokens: TokenCounter | None) -> TokenCounter:
    """The count every limit is held to: the counter's, but never under one
    token per ``CHARS_PER_TOKEN`` characters, so text a tokenizer scores as
    one unknown token (a long run with no spaces: base64, a row of emoji)
    still pays for its size. Text with a lone surrogate is counted with it
    replaced, so no counter fails on it."""
    count = count_tokens or _bicardinal_tokens

    def counted(text: str) -> int:
        try:
            n = count(text)
        except (TypeError, UnicodeEncodeError):
            n = count(text.encode("utf-8", "replace").decode("utf-8"))
        return max(n, -(-len(text) // CHARS_PER_TOKEN))

    return counted


def _fits(count: TokenCounter, text: str, budget: int) -> bool:
    # A text too long to fit at CHARS_PER_TOKEN is not handed to the counter.
    return len(text) <= budget * CHARS_PER_TOKEN and count(text) <= budget


def _clean(value, what: str):
    """An argument with every string valid Unicode, or ValueError: a lone
    surrogate, as a tool call's JSON can carry, cannot be printed, logged or
    counted."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            try:
                item.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError(f"{what} holds text that is not valid Unicode") from None
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return value


def _short(text: str, size: int = _LABEL_CHARS) -> str:
    return text if len(text) <= size else text[: size - 1] + "…"


def _check_seconds(value) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 600:
        raise ValueError(f"timeout must be a number of seconds, above 0 and at most 600, not {value!r}")


def _check(name: str, value, low: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an integer of at least {low}, not {value!r}")


# --- paths --------------------------------------------------------------------

_INDEX = re.compile(r"-?[0-9]+")  # ASCII digits only: "²" and "۳" are keys


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _text_step(step) -> tuple[str, int, int | None] | None:
    if isinstance(step, dict) and len(step) == 1:
        ((unit, bounds),) = step.items()
        if unit in ("chars", "lines") and isinstance(bounds, list) and 1 <= len(bounds) <= 2:
            start = bounds[0]
            end = bounds[1] if len(bounds) == 2 else None
            if _is_int(start) and (end is None or _is_int(end)):
                return unit, start, end
    return None


def _literal_key(step) -> str | None:
    if isinstance(step, dict) and len(step) == 1 and isinstance(step.get("key"), str):
        return step["key"]
    return None


def _is_range(step) -> bool:
    return isinstance(step, list) and len(step) == 2 and all(_is_int(b) for b in step)


def format_path(path: list) -> str:
    """A path as a reader writes it: ``pages[39].markdown``."""
    out = ""
    for step in path:
        text = _text_step(step)
        literal = _literal_key(step)
        if text is not None:
            unit, start, end = text
            out += f"[{unit} {start}:{'' if end is None else end}]"
        elif literal is not None:
            out += f"[{json.dumps(literal, ensure_ascii=False)}]"
        elif step == "*":
            out += "[*]"
        elif _is_int(step):
            out += f"[{step}]"
        elif _is_range(step):
            out += f"[{step[0]}:{step[1]}]"
        elif isinstance(step, str) and step.isidentifier():
            out += ("." if out else "") + step
        else:
            out += f"[{json.dumps(step, ensure_ascii=False, default=repr)}]"
    return out or "(the whole document)"


def parse_path(path) -> list:
    """A path given as a list of steps, or as a JSON Pointer string (RFC
    6901): ``""`` is the whole document, ``"/pages/39/markdown"`` a value in
    it. A pointer's parts are keys; one that is all digits reads a list's
    item when it meets a list."""
    if isinstance(path, str):
        if path == "":
            return []
        if not path.startswith("/"):
            raise ValueError(f"a pointer starts with '/': {_short(path)!r}")
        return [part.replace("~1", "/").replace("~0", "~") for part in path[1:].split("/")]
    if isinstance(path, (list, tuple)):
        return list(path)
    raise ValueError(f"a path is a list of steps or a pointer string, not {type(path).__name__}")


def _kind(value) -> str:
    if isinstance(value, dict):
        return "an object"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, str):
        return "a text"
    if value is None:
        return "null"
    return f"a {type(value).__name__}"


def _keys_hint(value: dict) -> str:
    keys = list(value)
    shown = ", ".join(_short(json.dumps(k, ensure_ascii=False), 40) for k in keys[:30])
    return shown + (f", …+{len(keys) - 30} more" if len(keys) > 30 else "")


@dataclass
class _Found:
    path: list
    value: Any = None
    error: str | None = None


def _lines(text: str) -> list[str]:
    return [line.removesuffix("\r") for line in text.split("\n")]


def _slice_text(value: str, unit: str, start: int, end: int | None) -> tuple[str, dict]:
    """The slice, and its step with the bounds made absolute, so a path
    built on it reads the same span again."""
    if unit == "chars":
        lo, hi, _ = slice(start, end).indices(len(value))
        hi = max(lo, hi)
        return value[lo:hi], {"chars": [lo, hi]}
    lines = _lines(value)
    lo, hi, _ = slice(start, end).indices(len(lines))
    hi = max(lo, hi)
    return "\n".join(lines[lo:hi]), {"lines": [lo, hi]}


def _index_error(here, value, step) -> str:
    return f"{format_path(here)} has {len(value)} items, so [{step}] is out of range"


def _step(here: list, value, step) -> list[_Found]:
    text = _text_step(step)
    literal = _literal_key(step)
    if literal is not None:
        step = literal
    if text is not None:
        if not isinstance(value, str):
            return [_Found(here, error=f"{format_path(here)} is {_kind(value)}, not a text; a chars or lines slice reads a text")]
        sliced, exact = _slice_text(value, *text)
        return [_Found(here + [exact], sliced)]
    if step == "*" and literal is None:
        if isinstance(value, dict):
            return [_Found(here + [k], v) for k, v in value.items()]
        if isinstance(value, list):
            return [_Found(here + [i], v) for i, v in enumerate(value)]
        return [_Found(here, error=f"{format_path(here)} is {_kind(value)}; '*' takes every key of an object or item of a list")]
    if _is_int(step) or (isinstance(step, str) and isinstance(value, list) and _INDEX.fullmatch(step)):
        index = int(step)
        if not isinstance(value, list):
            return [_Found(here, error=f"{format_path(here)} is {_kind(value)}, not a list" + (f"; its keys: {_keys_hint(value)}" if isinstance(value, dict) else ""))]
        if not -len(value) <= index < len(value):
            return [_Found(here, error=_index_error(here, value, index))]
        index %= len(value)
        return [_Found(here + [index], value[index])]
    if _is_range(step):
        if not isinstance(value, list):
            hint = "; for part of a text use {\"chars\": [start, end]} or {\"lines\": [start, end]}" if isinstance(value, str) else ""
            return [_Found(here, error=f"{format_path(here)} is {_kind(value)}; a [start, end] range takes items of a list{hint}")]
        start, end, _ = slice(*step).indices(len(value))
        return [_Found(here + [i], value[i]) for i in range(start, end)]
    if isinstance(step, str):
        if isinstance(value, dict):
            if step in value:
                return [_Found(here + [step], value[step])]
            return [_Found(here, error=f"no key {_short(json.dumps(step, ensure_ascii=False))} at {format_path(here)}; its keys: {_keys_hint(value)}")]
        extra = f"; it has {len(value)} items, indexed from 0" if isinstance(value, list) else ""
        return [_Found(here, error=f"{format_path(here)} is {_kind(value)}, which has no key {_short(json.dumps(step, ensure_ascii=False))}{extra}")]
    return [_Found(here, error=f"{_short(json.dumps(step, ensure_ascii=False, default=repr))} is not a step: use a key, an index, '*', [start, end], {{\"chars\": [start, end]}}, {{\"lines\": [start, end]}} or {{\"key\": name}}")]


def resolve(document: Any, path: list) -> list[_Found]:
    """Every value a path reaches, each with its concrete path, or the error
    that stopped it, phrased to say what is there instead."""
    frontier = [_Found([], document)]
    for step in path:
        nxt: list[_Found] = []
        for found in frontier:
            nxt.extend([found] if found.error is not None else _step(found.path, found.value, step))
        frontier = nxt
    return frontier


def _depth_ok(value, limit: int = MAX_DEPTH) -> bool:
    """Whether a value nests no deeper than ``limit``, checked without
    recursion so a hostile document cannot exhaust the stack."""
    stack = [(value, 0)]
    while stack:
        item, level = stack.pop()
        if isinstance(item, (dict, list)):
            if level >= limit:
                return False
            stack.extend((v, level + 1) for v in (item.values() if isinstance(item, dict) else item))
    return True


def check_document(document: Any) -> str:
    """The document as JSON, or ValueError when it is not one bicardinal can
    keep and read: plain JSON values only, finite numbers, at most
    ``MAX_DEPTH`` levels deep."""
    if not _depth_ok(document):
        raise ValueError(f"the document nests deeper than {MAX_DEPTH} levels")
    try:
        encoded = json.dumps(document, ensure_ascii=False, allow_nan=False)
        encoded.encode("utf-8")  # a lone surrogate cannot be stored
        return encoded
    except UnicodeEncodeError as e:
        raise ValueError("the document holds text that is not valid Unicode") from e
    except (TypeError, ValueError) as e:
        raise ValueError(f"the document is not plain JSON: {e}") from e


def _deep_guard(fn):
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except RecursionError as e:
            raise QueryError("the document is nested too deeply to read") from e

    run.__name__, run.__doc__, run.__wrapped__ = fn.__name__, fn.__doc__, fn
    return run


# --- outline ------------------------------------------------------------------


def _key(key: str) -> str:
    return _short(key, 60) if key.isidentifier() else _short(json.dumps(key, ensure_ascii=False), 60)


def _text_sketch(value: str) -> str:
    lines = value.count("\n") + 1
    if len(value) <= 40 and lines == 1:
        return "text"
    return f"text({len(value):,} chars" + (f", {lines:,} lines)" if lines > 1 else ")")


def _scalar_sketch(value) -> str:
    if isinstance(value, str):
        return "text"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "number"
    return "null"


def _sketch(value, level: int) -> str:
    if isinstance(value, dict):
        if not value:
            return "{}"
        if level >= _OUTLINE_DEPTH:
            return f"{{{len(value)} keys}}"
        keys = list(value)[:_OUTLINE_KEYS]
        parts = [f"{_key(k)}: {_sketch(value[k], level + 1)}" for k in keys]
        more = f", …+{len(value) - _OUTLINE_KEYS} keys" if len(value) > _OUTLINE_KEYS else ""
        return "{" + ", ".join(parts) + more + "}"
    if isinstance(value, list):
        if not value:
            return "[]"
        if level >= _OUTLINE_DEPTH + 2:  # a list adds a level and only one sketch
            return f"[{len(value):,} items]"
        return f"[{len(value):,} × {_item_sketch(value[:_OUTLINE_SAMPLE], level + 1)}]"
    if isinstance(value, str):
        return _text_sketch(value)
    return _scalar_sketch(value)


def _item_sketch(items: list, level: int) -> str:
    """One shape for a list's items, from a sample: the union of the keys of
    object items, the shape of the first list item, or the one scalar kind
    they share. Each item is looked at once."""
    if all(isinstance(i, dict) for i in items):
        merged: dict = {}
        for item in items:
            for k, v in item.items():
                merged.setdefault(k, v)
        return _sketch(merged, level)
    if all(isinstance(i, list) for i in items):
        return _sketch(items[0], level)
    kinds = {"object" if isinstance(i, dict) else "list" if isinstance(i, list) else _scalar_sketch(i) for i in items}
    return kinds.pop() if len(kinds) == 1 else "mixed"


_HEADING = re.compile(r"[ ]{0,3}(#{1,6})[ \t]+(\S.*)")
_FENCE = re.compile(r"[ ]{0,3}(```|~~~)")


def _headings(text: str) -> list[tuple[int, str]]:
    """Markdown headings, ``# Title`` style, with their line numbers;
    lines inside fenced code are passed by."""
    found = []
    fenced = False
    for number, line in enumerate(_lines(text)):
        if _FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced and (m := _HEADING.fullmatch(line)):
            found.append((number, _short(m.group(2).rstrip(" #"), 80)))
    return found


@_deep_guard
def outline(document: Any) -> str:
    """The document's shape in a few lines: keys and their kinds, how many
    items each list holds and what one looks like, how long each text is,
    and a text's headings. What a reader needs to ask for a path without
    seeing the content. Never longer than a few thousand characters."""
    if isinstance(document, str):
        out = _text_sketch(document)
        heads = _headings(document)
        if heads:
            shown = "; ".join(f"{t} (line {n})" for n, t in heads[:_OUTLINE_HEADINGS])
            more = f"; …+{len(heads) - _OUTLINE_HEADINGS} more" if len(heads) > _OUTLINE_HEADINGS else ""
            out += f"\nheadings: {shown}{more}"
    elif isinstance(document, dict) and document:
        keys = list(document)[: _OUTLINE_KEYS * 2]
        lines = [f" {_key(k)}: {_sketch(document[k], 1)}" for k in keys]
        if len(document) > len(keys):
            lines.append(f" …+{len(document) - len(keys)} keys")
        out = "{" + ",\n".join(lines)[1:] + "}"
    else:
        out = _sketch(document, 0)
    if len(out) > _OUTLINE_CHARS:
        out = out[:_OUTLINE_CHARS] + " …[outline cut; read a path to see more]"
    return out


# --- shaping and budgets --------------------------------------------------------


def _next_chars(path: list | None, start: int, end: int) -> str:
    """Where the rest of a cut text is read: the path with a chars step,
    merged with a chars step the path already ends in, whose bounds are
    absolute. A query's output has no path: the rest is asked of the query."""
    if path is None:
        return f"; to see the rest, slice it in the query, e.g. .[{start}:]"
    if path and (text := _text_step(path[-1])) is not None and text[0] == "chars":
        base = text[1]
        nxt = path[:-1] + [{"chars": [base + start, base + end]}]
    else:
        nxt = path + [{"chars": [start, end]}]
    return f"; next: {json.dumps(nxt, ensure_ascii=False)}"


def _cut_text(value: str, keep: int, path: list | None) -> str:
    return value[:keep] + f" …[cut at char {keep:,} of {len(value):,}{_next_chars(path, keep, len(value))}]"


def _summary(value) -> str | None:
    if isinstance(value, dict):
        return f"{{{len(value)} keys: {_keys_hint(value)}}}"
    if isinstance(value, list):
        return f"[{len(value)} items]"
    return None  # a scalar is shown whole or not at all


def _shape(value, path, *, depth, max_items, max_text, level=0):
    """The value with every limit applied: texts over max_text cut, lists and
    objects past max_items cut, anything below depth summarised. Each cut
    names the path, or the range, that reads what it left out."""
    if isinstance(value, str):
        if max_text is not None and len(value) > max_text:
            return _cut_text(value, max_text, path)
        return value
    if isinstance(value, (dict, list)) and value and depth is not None and level >= depth:
        return _summary(value)
    sub = (lambda step: None) if path is None else (lambda step: path + [step])
    if isinstance(value, dict):
        keys = list(value)
        out = {
            k: _shape(value[k], sub(k), depth=depth, max_items=max_items, max_text=max_text, level=level + 1)
            for k in keys[:max_items]
        }
        if len(keys) > max_items:
            marker = "…"
            while marker in value:
                marker += "…"
            rest = ", ".join(_short(json.dumps(k, ensure_ascii=False), 40) for k in keys[max_items : max_items + 20])
            out[marker] = f"+{len(keys) - max_items} more keys, read each by name: {rest}"
        return out
    if isinstance(value, list):
        out = [
            _shape(v, sub(i), depth=depth, max_items=max_items, max_text=max_text, level=level + 1)
            for i, v in enumerate(value[:max_items])
        ]
        if len(value) > max_items:
            more = f"…+{len(value) - max_items} more items"
            if path is not None:
                more += f"; next: {json.dumps(path + [[max_items, min(len(value), 2 * max_items)]], ensure_ascii=False)}"
            else:
                more += f"; to see them, slice it in the query, e.g. .[{max_items}:{2 * max_items}]"
            out.append(more)
        return out
    return value


def _render(label: str, value) -> str:
    body = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return f"{label}:\n{body}" if label else body


def _fit(label, path, value, opts, remaining, count) -> tuple[str, bool] | None:
    """The value rendered within the remaining tokens, shortened as far as it
    must be and marked where it was, or None when not even a summary fits.
    Texts are shortened before lists, so the structure stays in view."""
    if remaining <= 0:
        return None
    # No text longer than the whole budget in characters can be shown, so
    # cut every text to that before rendering or counting anything.
    reach = remaining * CHARS_PER_TOKEN
    opts = dict(opts, max_text=reach if opts["max_text"] is None else min(reach, opts["max_text"]))
    shaped = _shape(value, path, **opts)
    text = _render(label, shaped)
    if _fits(count, text, remaining):
        return text, shaped != value  # a limit cut something
    if isinstance(value, str):
        lo, hi = 0, min(opts["max_text"], len(value))
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = _render(label, _cut_text(value, mid, path))
            if _fits(count, candidate, remaining):
                best, lo = candidate, mid + 1
            else:
                hi = mid - 1
        return (best, True) if best is not None else None
    if isinstance(value, (dict, list)):
        for max_items in (opts["max_items"], 20, 10, 5, 2):
            if max_items > opts["max_items"]:
                continue
            for max_text in (2000, 500, 160, 60):
                tried = dict(opts, max_items=max_items)
                tried["max_text"] = min(max_text, opts["max_text"])
                text = _render(label, _shape(value, path, **tried))
                if _fits(count, text, remaining):
                    return text, True
    summary = _summary(value)
    if summary is None:
        return None
    text = _render(label, summary)
    return (text, True) if _fits(count, text, remaining) else None


@dataclass
class ReadResult:
    """What a read, a grep or a query came to: ``text`` is what to show, with
    every cut marked and the way to the rest named in it. ``truncated`` is
    whether anything was cut or left out for a limit. ``tokens`` is the
    count of ``text``, never above the limit asked for."""

    text: str
    truncated: bool = False
    tokens: int = 0
    values: list = field(default_factory=list)  # (path, value) pairs, uncut


@dataclass
class _Block:
    label: str
    text: str
    value: tuple | None = None  # (path, value) for ReadResult.values


def _hard_cut(text: str, limit: int, count) -> str:
    """The longest prefix of text, with a marker, within limit tokens: the
    last resort when even the notes do not fit."""
    marker = " …[cut to fit the limit]"
    lo, hi, best = 0, min(len(text), limit * CHARS_PER_TOKEN), ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid] + marker
        if _fits(count, candidate, limit):
            best, lo = candidate, mid + 1
        else:
            hi = mid - 1
    return best


def _settle(blocks: list[_Block], notes: Callable[[list[str]], list[str]], sep: str, limit: int, count):
    """Text from the blocks and the notes, counted whole, so the separators
    and the notes are paid for too. The most blocks, from the front, that fit
    with notes naming the rest are kept; found by halving, so a long answer
    is counted a few times, not once per block. Returns (text, blocks kept)."""

    def compose(k: int) -> str:
        dropped = [b.label for b in blocks[k:]]
        return sep.join([b.text for b in blocks[:k]] + notes(dropped))

    lo, hi = 0, len(blocks)
    if _fits(count, compose(hi), limit):
        return compose(hi), blocks
    while lo < hi:  # the largest k that fits, if any does
        mid = (lo + hi + 1) // 2
        if _fits(count, compose(mid), limit):
            lo = mid
        else:
            hi = mid - 1
    text = compose(lo)
    if _fits(count, text, limit):
        return text, blocks[:lo]
    # Not even the notes alone fit: name less, then cut.
    text = sep.join(notes([b.label for b in blocks][:1]))
    if _fits(count, text, limit):
        return text, []
    return _hard_cut(text, limit, count), []


def _left_out_note(labels: list[str], limit: int) -> str:
    shown = ", ".join(_short(label) for label in labels[:10])
    more = f", …+{len(labels) - 10} more" if len(labels) > 10 else ""
    return f"[Not returned, over the {limit:,}-token limit: {shown}{more}. Ask for them in another read.]"


@_deep_guard
def read(
    document: Any,
    paths: list | str | None = None,
    *,
    depth: int | None = None,
    max_items: int = DEFAULT_MAX_ITEMS,
    max_text: int | None = None,
    limit: int = DEFAULT_LIMIT,
    count_tokens: TokenCounter | None = None,
) -> ReadResult:
    """The values at ``paths``: a list of paths, each a list of steps or a
    JSON Pointer string, or one pointer string alone. With no paths, the
    outline. ``depth`` expands objects and lists that many levels and
    summarises below; ``max_items`` caps every list, every object's keys, and
    the values one path matches; ``max_text`` cuts every text. Everything
    together stays within ``limit`` tokens, by ``count_tokens``."""
    count = _counter(count_tokens)
    _check("limit", limit, MIN_LIMIT)
    _check("max_items", max_items, 1)
    if max_text is not None:
        _check("max_text", max_text, 0)
    if depth is not None:
        _check("depth", depth, 0)
    _clean(paths, "a path")
    if paths is None or (isinstance(paths, (list, tuple)) and not paths):
        text = outline(document)
        if not _fits(count, text, limit):
            text = _hard_cut(text, limit, count)
            return ReadResult(text=text, truncated=True, tokens=count(text))
        return ReadResult(text=text, tokens=count(text))
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, (list, tuple)):
        raise ValueError(f"paths is a list of paths, not {type(paths).__name__}")
    if len(paths) > MAX_PATHS:
        raise ValueError(f"at most {MAX_PATHS} paths in one read; a wildcard or a range reads many values in one path")
    opts = {"depth": depth, "max_items": max_items, "max_text": max_text}
    found: list[_Found] = []
    notes: list[str] = []
    for raw in paths:
        try:
            path = parse_path(raw)
        except ValueError as e:
            found.append(_Found([], error=str(e)))
            continue
        hits = resolve(document, path)
        good = [h for h in hits if h.error is None]
        missing = len(hits) - len(good)
        if missing and good:  # a wildcard over items that do not all have it
            notes.append(f"[{_short(format_path(path))}: {missing:,} of the {len(hits):,} values it spans do not exist and are left out.]")
            hits = good
        elif missing:
            hits = [_Found(path, error=hits[0].error)]
        elif not hits:
            hits = [_Found(path, error="matched no values: the range or the list is empty")]
        if len(hits) > max_items:
            notes.append(
                f"[{_short(format_path(path))} matched {len(hits):,} values; the first {max_items} are shown. "
                f"Replace a '*' with a range, e.g. [{max_items}, {2 * max_items}], to see more.]"
            )
            hits = hits[:max_items]
        found.extend(hits)
    blocks: list[_Block] = []
    used = 0
    truncated = bool(notes)
    early: list[str] = []  # left out while fitting
    budget = limit - _NOTE_RESERVE
    for item in found:
        label = format_path(item.path)
        if item.error is not None:
            text = f"{_short(label)}:\n[error] {item.error}"
            if not _fits(count, text, budget - used):
                early.append(label)
                continue
            block = _Block(label, text)
        else:
            fitted = _fit(label, item.path, item.value, opts, budget - used, count)
            if fitted is None:
                early.append(label)
                continue
            text, cut = fitted
            truncated = truncated or cut
            block = _Block(label, text, (item.path, item.value))
        blocks.append(block)
        used += count(block.text) + 2

    def all_notes(dropped: list[str]) -> list[str]:
        out = list(notes)
        if early or dropped:
            out.append(_left_out_note(early + dropped, limit))
        return [" ".join(out)] if out else []

    text, kept = _settle(blocks, all_notes, "\n\n", limit, count)
    truncated = truncated or bool(early) or len(kept) < len(blocks)
    return ReadResult(
        text=text,
        truncated=truncated,
        tokens=count(text),
        values=[b.value for b in kept if b.value is not None],
    )


# --- grep ---------------------------------------------------------------------


def _leaves(value, path):
    """Every scalar under value with its path, depth first, without
    recursion."""
    stack = [(path, value)]
    while stack:
        here, item = stack.pop()
        if isinstance(item, dict):
            stack.extend(reversed([(here + [k], v) for k, v in item.items()]))
        elif isinstance(item, list):
            stack.extend(reversed([(here + [i], v) for i, v in enumerate(item)]))
        else:
            yield here, item


def grep(
    document: Any,
    pattern: str,
    *,
    within: list | str | None = None,
    ignore_case: bool = False,
    max_matches: int = 20,
    skip: int = 0,
    context: int = 60,
    limit: int = DEFAULT_LIMIT,
    count_tokens: TokenCounter | None = None,
    timeout: float = 5.0,
) -> ReadResult:
    """The lines where a regular expression matches, in every text and value
    under ``within`` (a path, with wildcards; the whole document by default;
    items a wildcard spans that lack the rest of the path are passed by).
    Each is its path, its line number in that text, and the line around the
    first match: up to ``context`` characters either side of it, and at most
    200 of the match itself. Matching runs on RE2, in time linear in the
    text; a pattern too large to run quickly is refused, and a search that
    runs past ``timeout`` seconds is stopped. ``skip`` pages past lines
    already seen: the answer names the next ``skip``."""
    return _grep(
        [(None, document)], pattern, within=within, ignore_case=ignore_case,
        max_matches=max_matches, skip=skip, context=context, limit=limit,
        count_tokens=count_tokens, timeout=timeout,
    )


def grep_many(documents: dict[str, Any], pattern: str, **options) -> ReadResult:
    """``grep`` over several documents, by name, each line labelled with its
    document's name. A document where ``within`` leads nowhere is passed by,
    and the answer says which."""
    return _grep(list(documents.items()), pattern, **options)


def _compile(pattern: str, ignore_case: bool):
    if not isinstance(pattern, str) or not pattern:
        raise QueryError("the pattern is empty")
    _clean(pattern, "the pattern")
    options = re2.Options()
    options.log_errors = False
    options.max_mem = _PATTERN_MEMORY
    try:
        regex = re2.compile(("(?i)" if ignore_case else "") + pattern, options)
    except Exception as e:
        reason = e.args[0] if e.args else e
        if isinstance(reason, bytes):
            reason = reason.decode(errors="replace")
        raise QueryError(f"the pattern does not compile: {_short(str(reason), 300)}") from e
    if regex.programsize > _PATTERN_SIZE:
        raise QueryError(
            "the pattern is too large to run quickly; use smaller counted repeats, "
            "such as .{0,200} in place of .{999}"
        )
    return regex


def _snippet(line: str, match, context: int) -> str:
    start, end = match.start(), match.end()
    shown_end = min(end, start + _MATCH_CHARS)
    left = max(0, start - context)
    right = min(len(line), shown_end + context) if shown_end == end else shown_end
    body = line[left:right]
    if shown_end < end:
        body += "…[match cut]"
    return ("…" if left else "") + body + ("…" if right < len(line) and shown_end == end else "")


@_deep_guard
def _grep(
    sources: list[tuple[str | None, Any]],
    pattern: str,
    *,
    within: list | str | None = None,
    ignore_case: bool = False,
    max_matches: int = 20,
    skip: int = 0,
    context: int = 60,
    limit: int = DEFAULT_LIMIT,
    count_tokens: TokenCounter | None = None,
    timeout: float = 5.0,
) -> ReadResult:
    count = _counter(count_tokens)
    _check("limit", limit, MIN_LIMIT)
    _check("max_matches", max_matches, 1)
    if max_matches > MAX_MATCHES:
        raise ValueError(f"max_matches is at most {MAX_MATCHES}; page with skip for more")
    _check_seconds(timeout)
    _clean(within, "within")
    _check("skip", skip, 0)
    _check("context", context, 0)
    regex = _compile(pattern, ignore_case)
    try:
        path = None if within in (None, [], "") else parse_path(within)
    except ValueError as e:
        raise QueryError(str(e)) from e
    stop_at = skip + max_matches + MAX_GREP_COUNT  # bounded, and past any page asked for
    deadline = time.monotonic() + timeout
    total = 0
    capped = False
    skipped: list[str] = []
    hits: list[tuple[str | None, list, int | None, str]] = []
    for name, document in sources:
        if capped:
            break
        roots = [_Found([], document)] if path is None else resolve(document, path)
        good = [r for r in roots if r.error is None]
        if not good:
            if name is None:
                raise QueryError(roots[0].error if roots else "`within` matched no values")
            skipped.append(name)
            continue
        for root in good:
            if capped:
                break
            for leaf, value in _leaves(root.value, root.path):
                if value is None:
                    continue
                text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                lines = _lines(text)
                numbered = isinstance(value, str) and len(lines) > 1  # a one-line value needs none
                for number, line in enumerate(lines):
                    if time.monotonic() > deadline:
                        raise QueryError(
                            f"the search ran longer than {timeout:g}s and was stopped; "
                            "narrow the pattern or `within`"
                        )
                    match = regex.search(line)  # a line counts once
                    if match is None:
                        continue
                    total += 1
                    if skip < total <= skip + max_matches:
                        hits.append((name, leaf, number if numbered else None, _snippet(line, match, context)))
                    if total >= stop_at:
                        capped = True
                        break
                if capped:
                    break

    def render(hit) -> str:
        name, leaf, number, snippet = hit
        parts = ([format_path(leaf)] if leaf else []) + ([f"line {number}"] if number is not None else [])
        where = " ".join(parts) or format_path(leaf)
        return (f"{name}: " if name is not None else "") + f"{where}: {snippet}"

    def compose(n_shown: int) -> str:
        seen = skip + n_shown
        head = f"{total:,}{'+' if capped else ''} matching line{'s' if total != 1 else ''}"
        if n_shown < total or skip:
            head += f"; showing {skip + 1}–{seen}" if n_shown else f"; none shown from {skip + 1}"
        out = [head] + [render(h) for h in hits[:n_shown]]
        if seen < total:
            out.append(f"[More: ask again with skip={seen}, or narrow the pattern or `within`.]")
        if capped:
            out.append(f"[Counting stopped at {total:,}; there are more. Narrow the pattern or `within`.]")
        if skipped:
            out.append(f"[Not searched, as `within` does not exist in them: {', '.join(_short(s) for s in skipped[:20])}]")
        return "\n".join(out)

    # As many lines as fit, in order and none skipped, so paging is exact;
    # found by halving, so a long answer is counted a few times only.
    n_shown = len(hits)
    if not _fits(count, compose(n_shown), limit):
        lo, hi = 0, n_shown
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _fits(count, compose(mid), limit):
                lo = mid
            else:
                hi = mid - 1
        n_shown = lo
    if n_shown == 0 and hits:  # not even one line fits whole: cut it to fit
        name, leaf, number, snippet = hits[0]
        lo, hi = 0, len(snippet)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            hits[0] = (name, leaf, number, snippet[:mid] + "…[cut]")
            if _fits(count, compose(1), limit):
                lo = mid
            else:
                hi = mid - 1
        hits[0] = (name, leaf, number, snippet[:lo] + "…[cut]")
        n_shown = 1 if lo > 0 and _fits(count, compose(1), limit) else 0
    text = compose(n_shown)
    if not _fits(count, text, limit):
        text = _hard_cut(text, limit, count)
    return ReadResult(
        text=text,
        truncated=capped or skip + n_shown < total or n_shown < len(hits),
        tokens=count(text),
        values=[((n, p) if n is not None else p, s) for n, p, _, s in hits[:n_shown]],
    )


# --- query --------------------------------------------------------------------

# Runs in a child process so a query that loops, or builds something huge,
# is stopped by a time and a memory limit instead of stopping the caller.
# The child is isolated: no environment, no working directory on its path,
# only jq's own directory added. The expression comes on stdin, ahead of the
# document, never on the command line. What it writes back is capped in
# bytes, so no query can make the caller hold more than that.
_JQ_RUNNER = r"""
import json, sys
cap, jq_dir, max_bytes = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
sys.path.append(jq_dir)
try:
    import jq
    expression = json.loads(sys.stdin.readline())
    try:
        program = jq.compile(expression)
    except Exception as e:
        sys.stderr.write(str(e)[:2000])
        sys.exit(2)
    document = json.load(sys.stdin)
    parts, size, more, big = [], 2, False, False
    try:
        for value in program.input_value(document):
            if len(parts) >= cap:
                more = True
                break
            if isinstance(value, str) and len(value) > max_bytes // 8:
                # A text is cut, and said so: no answer shows more than a
                # small part of a text this long, and 8 bytes a character
                # leaves room for any encoding and its quotes.
                value, big = value[: max_bytes // 8], True
            part = json.dumps(value, ensure_ascii=False)
            if size + len(part.encode()) + 1 > max_bytes:
                if not parts:
                    sys.stderr.write(str(len(part.encode())))
                    sys.exit(5)
                more = True
                break
            parts.append(part)
            size += len(part.encode()) + 1
    except Exception as e:
        if isinstance(e, MemoryError):
            raise
        sys.stderr.write(str(e)[:2000])
        sys.exit(3)
    sys.stdout.write('{"more": %s, "big": %s, "values": [%s]}' % (
        "true" if more else "false", "true" if big else "false", ",".join(parts)))
except MemoryError:
    sys.exit(4)
"""

_BASE_MB = 256  # an interpreter with jq loaded, before any document
MAX_OUTPUT_BYTES = 4 << 20  # what a query's child may write back
_JQ_OUT_OF_MEMORY = re.compile(r"^jq: error.*(cannot allocate|out of memory)", re.I)


def _jq_words(expression: str) -> str:
    r"""The expression with its comments and the text of its string literals
    taken out, so a check for a word sees only code. Follows jq's lexer:
    ``#`` starts a comment to the end of the line, continued by a backslash
    at its end; a string runs between double quotes, with backslash escapes
    and ``\(...)`` interpolations, which are code again and may hold
    strings of their own."""
    out: list[str] = []
    i, n = 0, len(expression)
    stack: list[int] = []  # open parentheses in each interpolation entered
    in_string = False
    while i < n:
        c = expression[i]
        if in_string:
            if c == "\\":
                if i + 1 < n and expression[i + 1] == "(":
                    stack.append(0)  # into code, inside an interpolation
                    in_string = False
                    out.append(" ( ")
                    i += 2
                    continue
                i += 2
                continue
            if c == '"':
                in_string = False
                out.append('"" ')
            i += 1
            continue
        if c == '"':
            in_string = True
            i += 1
            continue
        if c == "#":
            while i < n and expression[i] != "\n":
                if expression[i] == "\\" and i + 1 < n:
                    i += 2  # an escaped character, a newline too, stays in the comment
                    continue
                i += 1
            out.append(" ")
            continue
        if stack:
            if c == "(":
                stack[-1] += 1
            elif c == ")":
                if stack[-1] == 0:
                    stack.pop()
                    in_string = True  # back into the string the interpolation was in
                    out.append(" ) ")
                    i += 1
                    continue
                stack[-1] -= 1
        out.append(c)
        i += 1
    return "".join(out)


# jq's module system reads .jq and .json files from disk, by absolute path
# or by a search path the expression sets; nothing a query needs.
_MODULE_WORDS = re.compile(r"(?<![\w$.@])(import|include|modulemeta)(?![\w])")


def _limits(seconds: float, memory_mb: int):
    if os.name != "posix":
        return None  # only the wall-clock timeout holds there
    import resource  # in the parent: importing after fork can deadlock

    cpu = max(1, math.ceil(seconds)) + 1
    size = memory_mb * 1024 * 1024

    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_AS, (size, size))

    return apply


def _child_env() -> dict:
    if os.name == "nt":  # Python cannot start on Windows without these
        return {k: os.environ[k] for k in ("SYSTEMROOT", "SYSTEMDRIVE") if k in os.environ}
    return {}


def _jq_dir() -> str:
    """The directory jq is installed in, looked up on the absolute entries
    of the path only: never the working directory, where any file named
    jq.py would do."""
    here = os.getcwd()
    places = [p for p in sys.path if p and os.path.isabs(p) and os.path.abspath(p) != here]
    spec = importlib.machinery.PathFinder.find_spec("jq", places)
    if spec is None or spec.origin is None:
        raise QueryError("jq is not installed")
    return os.path.dirname(spec.origin)


@_deep_guard
def query(
    document: Any,
    expression: str,
    *,
    timeout: float = 2.0,
    memory_mb: int = 256,
    max_outputs: int = 1000,
    max_items: int = DEFAULT_MAX_ITEMS,
    max_text: int | None = None,
    limit: int = DEFAULT_LIMIT,
    count_tokens: TokenCounter | None = None,
) -> ReadResult:
    """A jq expression run over the document, for what a path cannot say:
    filtering, counting, sorting, reshaping. It runs in an isolated child
    process, with no environment of the caller's and no files, held to
    ``timeout`` seconds and ``memory_mb`` of memory beyond what holding the
    document takes; jq's ``import``, ``include`` and ``modulemeta`` are
    refused. At most ``MAX_OUTPUT_BYTES`` of output comes back. Its outputs
    are shown within ``limit`` tokens, cut and marked like a read."""
    count = _counter(count_tokens)
    _check("limit", limit, MIN_LIMIT)
    _check("max_items", max_items, 1)
    _check("max_outputs", max_outputs, 1)
    _check("memory_mb", memory_mb, 16)
    if memory_mb > 64 * 1024:
        raise ValueError("memory_mb is at most 65536")
    _check_seconds(timeout)
    if max_text is not None:
        _check("max_text", max_text, 0)
    if not isinstance(expression, str) or not expression.strip():
        raise QueryError("the expression is empty")
    _clean(expression, "the expression")
    if "\x00" in expression:
        raise QueryError("the expression holds a NUL character")
    if _MODULE_WORDS.search(_jq_words(expression)):
        raise QueryError("import, include and modulemeta are not available; write the query in one expression")
    try:
        payload = check_document(document).encode()
    except ValueError as e:
        raise QueryError(str(e)) from e
    # The child holds the document several times over (its JSON, Python's
    # objects, jq's), so its cap grows with the document; memory_mb is what
    # the query itself may use on top.
    cap_mb = _BASE_MB + memory_mb + 12 * len(payload) // (1024 * 1024)
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", _JQ_RUNNER, str(max_outputs), _jq_dir(), str(MAX_OUTPUT_BYTES)],
            input=json.dumps(expression).encode() + b"\n" + payload,
            capture_output=True,
            timeout=timeout,
            env=_child_env(),
            cwd=os.path.abspath(os.sep),
            preexec_fn=_limits(timeout, cap_mb),
        )
    except subprocess.TimeoutExpired as e:
        raise QueryError(f"the query ran longer than {timeout:g}s and was stopped; narrow it") from e
    error = done.stderr.decode(errors="replace").strip()
    code = done.returncode
    if code == 2:
        raise QueryError(f"the expression does not compile: {_short(error, 500)}")
    if code == 5:
        raise QueryError(
            f"the query's result is {int(error or 0):,} bytes, over the {MAX_OUTPUT_BYTES:,} that can come back; "
            "narrow it or slice it, e.g. .[:100]"
        )
    if code == 4 or (code == 3 and _JQ_OUT_OF_MEMORY.match(error)) or code in (-signal.SIGABRT, -signal.SIGSEGV):
        raise QueryError(f"the query needed more than {memory_mb} MB and was stopped; narrow it")
    if code == 3:
        raise QueryError(f"the query failed: {_short(error, 500) or 'no reason given'}")
    if code != 0:  # killed by the CPU limit
        raise QueryError(f"the query was stopped after using its {timeout:g}s")
    result = json.loads(done.stdout)
    outputs = result["values"]
    opts = {"depth": None, "max_items": max_items, "max_text": max_text}
    many = len(outputs) > 1
    blocks: list[_Block] = []
    used = 0
    truncated = bool(result["more"] or result["big"])
    early = 0
    budget = limit - _NOTE_RESERVE
    for index, value in enumerate(outputs):
        label = f"[{index}]" if many else ""
        fitted = _fit(label, None, value, opts, budget - used, count)
        if fitted is None:
            early = len(outputs) - index
            break
        text, cut = fitted
        truncated = truncated or cut
        blocks.append(_Block(label, text, ([index], value)))
        used += count(text) + 2
    if not outputs:
        blocks.append(_Block("", "(no output)"))

    def all_notes(dropped: list[str]) -> list[str]:
        out = []
        missing = early + len(dropped)
        if missing:
            out.append(f"[{missing} more outputs not shown, over the {limit:,}-token limit; narrow the query or slice its result.]")
        if result["more"]:
            out.append(f"[Stopped after {len(outputs):,} outputs; narrow the query.]")
        return [" ".join(out)] if out else []

    text, kept = _settle(blocks, all_notes, "\n\n", limit, count)
    return ReadResult(
        text=text,
        truncated=truncated or bool(early) or len(kept) < len(blocks),
        tokens=count(text),
        values=[b.value for b in kept if b.value is not None],
    )
