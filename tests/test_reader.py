from __future__ import annotations

import json
import time

import pytest

from bicardinal import QueryError
from bicardinal import reader

BOOK = {
    "title": "Kitchen manual",
    "chapters": [
        {"title": "Knives", "pages": [1, 2]},
        {"title": "Reduce the Sodium", "pages": [3, 4]},
    ],
    "pages": [
        {"index": i, "markdown": f"# Page {i}\n" + "\n".join(f"line {j} of page {i}" for j in range(1, 30))}
        for i in range(120)
    ],
    "meta": {"source": "manual.pdf", "page count": 120},
}
BOOK["pages"][7]["markdown"] += "\nUse less SALT and taste for sodium."


def words(text: str) -> int:  # a counter any caller could plug in
    return len(text.split())


# --- outline ---------------------------------------------------------------------


def test_an_outline_names_keys_counts_and_kinds():
    text = reader.outline(BOOK)
    assert "chapters: [2 × {title: text, pages: [2 × int]}]" in text
    assert "pages: [120 × {index: int, markdown: text(" in text
    assert '"page count": int' in text  # a key that is not a name is quoted


def test_a_text_outline_lists_its_headings_with_their_lines():
    text = reader.outline("intro\n# One\nbody\n## Two\nmore")
    assert "5 lines" in text
    assert "One (line 1); Two (line 3)" in text


def test_reading_with_no_path_gives_the_outline():
    assert reader.read(BOOK).text == reader.outline(BOOK)


# --- paths -------------------------------------------------------------------------


def test_keys_indexes_negative_and_json_pointer():
    assert reader.read(BOOK, [["chapters", 1, "title"]]).text == "chapters[1].title:\nReduce the Sodium"
    assert reader.read(BOOK, [["chapters", -1, "title"]]).values == [(["chapters", 1, "title"], "Reduce the Sodium")]
    assert reader.read(BOOK, "/meta/source").values == [(["meta", "source"], "manual.pdf")]
    assert reader.read(BOOK, [["meta", "page count"]]).values[0][1] == 120


def test_wildcards_and_ranges():
    titles = reader.read(BOOK, [["chapters", "*", "title"]]).values
    assert [v for _, v in titles] == ["Knives", "Reduce the Sodium"]
    indexes = reader.read(BOOK, [["pages", [10, 13], "index"]]).values
    assert [v for _, v in indexes] == [10, 11, 12]


def test_slices_of_a_text_by_characters_and_lines():
    page = BOOK["pages"][3]["markdown"]
    (_, chars), = reader.read(BOOK, [["pages", 3, "markdown", {"chars": [2, 8]}]]).values
    assert chars == page[2:8]
    (_, lines), = reader.read(BOOK, [["pages", 3, "markdown", {"lines": [1, 3]}]]).values
    assert lines == "line 1 of page 3\nline 2 of page 3"


def test_a_wrong_path_says_what_is_there_instead():
    text = reader.read(BOOK, [["chapter"], ["pages", 500], ["title", {"lines": [0, 1]}, "x"], ["meta", 0]]).text
    assert 'chapter:\n[error] no key "chapter" at (the whole document); its keys: "title", "chapters"' in text
    assert "pages has 120 items, so [500] is out of range" in text
    assert "is a text, which has no key" in text
    assert "meta is an object, not a list; its keys:" in text


# --- limits --------------------------------------------------------------------------


def test_a_cut_text_names_the_slice_that_reads_the_rest():
    page = BOOK["pages"][0]["markdown"]
    first = reader.read(BOOK, [["pages", 0, "markdown"]], max_text=100)
    assert first.truncated
    marker = first.text.split("next: ")[1].removesuffix("]")  # the marker's own bracket
    rest = reader.read(BOOK, [json.loads(marker)])
    assert page[:100] + rest.values[0][1] == page


def test_a_long_list_is_cut_at_max_items_with_the_next_range():
    result = reader.read(BOOK, [["pages", "*", "index"]], max_items=5)
    assert [v for _, v in result.values] == [0, 1, 2, 3, 4]
    assert "matched 120 values; the first 5 are shown" in result.text and result.truncated
    nested = reader.read(BOOK, [["pages"]], max_items=3, max_text=10)
    assert '…+117 more items; next: [\\"pages\\", [3, 6]]' in nested.text or '"…+117 more items; next: ["pages", [3, 6]]"' in nested.text


def test_depth_summarises_below_it():
    text = reader.read(BOOK, [["chapters"]], depth=1).text
    assert "{2 keys: " in text and "Knives" not in text


@pytest.mark.parametrize("limit", [100, 200, 1000])
def test_an_answer_stays_within_its_token_limit(limit):
    result = reader.read(BOOK, [["pages"], ["chapters"]], limit=limit, count_tokens=words)
    assert result.tokens <= limit and reader._counter(words)(result.text) == result.tokens
    assert result.truncated


def test_what_does_not_fit_is_named_for_another_read():
    result = reader.read(BOOK, [["pages", 1, "markdown"], ["pages", 2, "markdown"]], limit=200, count_tokens=words)
    assert "pages[1].markdown" in result.text
    assert "Not returned, over the 200-token limit: pages[2].markdown" in result.text


def test_the_default_counter_is_bicardinals():
    from bicardinal.services.chunking import count_tokens

    result = reader.read(BOOK, [["pages", 4]])
    assert result.tokens == count_tokens(result.text)


# --- grep ------------------------------------------------------------------------------


def test_grep_gives_path_and_a_line_read_can_use():
    result = reader.grep(BOOK, "sodium")
    assert result.text.startswith("1 matching line\n")
    assert "Reduce the Sodium" not in result.text  # case matters
    hit = [line for line in result.text.splitlines() if line.startswith("pages[7]")][0]
    number = int(hit.split(" line ")[1].split(":")[0])
    (_, line), = reader.read(BOOK, [["pages", 7, "markdown", {"lines": [number, number + 1]}]]).values
    assert "sodium" in line


def test_grep_ignoring_case_within_a_path_and_paged():
    everywhere = reader.grep(BOOK, "sodium", ignore_case=True)
    assert "2 matching lines" in everywhere.text
    assert "chapters[1].title: Reduce the Sodium" in everywhere.text  # one line: no number
    titles = reader.grep(BOOK, "sodium", ignore_case=True, within=["chapters", "*", "title"])
    assert "1 matching line" in titles.text
    page = reader.grep(BOOK, r"line \d+ of page", max_matches=10)
    assert page.truncated and "ask again with skip=10" in page.text
    following = reader.grep(BOOK, r"line \d+ of page", max_matches=10, skip=10)
    assert "showing 11–20" in following.text


def test_grep_many_labels_by_document_and_skips_where_within_is_missing():
    result = reader.grep_many({"book.json": BOOK, "notes.txt": "low sodium\nok"}, "sodium", within=["pages"])
    assert "book.json: pages[7].markdown line" in result.text
    assert "Not searched, as `within` does not exist in them: notes.txt" in result.text


def test_a_bad_or_hostile_pattern_cannot_hang():
    with pytest.raises(QueryError, match="does not compile"):
        reader.grep(BOOK, "(unclosed")
    started = time.monotonic()
    reader.grep({"t": "a" * 100_000 + "!"}, r"(a+)+$")  # backtracking engines hang here
    assert time.monotonic() - started < 2


# --- query ------------------------------------------------------------------------------


def test_query_filters_and_counts():
    result = reader.query(BOOK, '[.pages[] | select(.markdown | test("sodium"; "i")) | .index]')
    assert json.loads(result.text) == [7]
    assert reader.query(BOOK, ".chapters | length").text == "2"
    many = reader.query(BOOK, ".chapters[].title")
    assert many.text == "[0]:\nKnives\n\n[1]:\nReduce the Sodium"


def test_query_outputs_are_cut_like_a_read():
    result = reader.query(BOOK, "[.pages[].index]", max_items=4)
    assert json.loads(result.text)[:4] == [0, 1, 2, 3] and result.truncated
    small = reader.query(BOOK, ".pages", limit=100, count_tokens=words)
    assert small.tokens <= 100 and small.truncated


def test_a_broken_or_runaway_query_is_stopped():
    with pytest.raises(QueryError, match="does not compile"):
        reader.query(BOOK, ".pages[")
    with pytest.raises(QueryError, match="longer than 1s"):
        reader.query(BOOK, "def f: f; f", timeout=1)
    with pytest.raises(QueryError, match="more than 32 MB"):
        reader.query({}, "[range(3e7) | tostring] | length", timeout=20, memory_mb=32)


# --- found by adversarial testing ---------------------------------------------------------


def test_a_query_sees_no_environment_and_no_files(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "sk-secret")
    assert reader.query({}, "$ENV.FAKE_API_KEY").text == "null"
    (tmp_path / "data.json").write_text('{"secret": 1}')
    with pytest.raises(QueryError, match="import, include and modulemeta"):
        reader.query({}, f'import "data" as $d {{search: "{tmp_path}"}}; $d')
    (tmp_path / "jq.py").write_text("compile = None")
    monkeypatch.chdir(tmp_path)  # a jq.py where the caller stands is not loaded
    assert reader.query({"a": 1}, ".a").text == "1"


@pytest.mark.parametrize("limit", [100, 150, 400, 2000, 8000])
@pytest.mark.parametrize("counter", [None, len, words])
def test_the_limit_holds_for_every_shape_of_answer(limit, counter):
    count = reader._counter(counter)  # the counter, floored at chars / 8
    wide = {"k" * 3000 + str(i): i for i in range(40)}
    many = {"items": [{"t": "x" * 50} for _ in range(3000)]}
    for result in (
        reader.read(BOOK, [["pages", "*", "markdown"]], limit=limit, count_tokens=counter),
        reader.read(BOOK, [["pages"], ["chapters"], ["meta"]], limit=limit, count_tokens=counter),
        reader.read(many, [["items", "*", "t"]], limit=limit, count_tokens=counter),
        reader.read(wide, None, limit=limit, count_tokens=counter),
        reader.read({"k" * 20000: "v"}, [["k" * 20000]], limit=limit, count_tokens=counter),
        reader.grep(BOOK, "line", limit=limit, count_tokens=counter),
        reader.query(BOOK, ".pages[]", limit=limit, count_tokens=counter),
    ):
        assert result.tokens <= limit and result.tokens == count(result.text)


def test_grep_pages_exactly_past_long_lines():
    text = "\n".join(("LONG " + "z" * 3000) if i % 7 == 3 else f"short {i}" for i in range(60))
    seen, skip = [], 0
    for _ in range(100):
        result = reader.grep({"t": text}, ".", max_matches=10, skip=skip, limit=400, count_tokens=len)
        seen += [int(line.split(" line ")[1].split(":")[0]) for line in result.text.splitlines() if " line " in line]
        if "skip=" not in result.text:
            break
        skip = int(result.text.split("skip=")[1].split(",")[0])
    assert seen == list(range(60))


def test_grep_counts_past_its_cap_when_asked_and_says_it_was_capped():
    many = {"t": "\n".join("x" for _ in range(20000))}
    assert reader.grep(many, "x", skip=9995).truncated
    assert "showing 12001–12002" in reader.grep(many, "x", skip=12000, max_matches=2).text


def test_a_wildcard_passes_by_items_without_the_rest_of_the_path():
    doc = {"p": [{"m": "salt"}, {"x": "salt"}]}
    assert reader.grep(doc, "salt", within=["p", "*", "m"]).text == "1 matching line\np[0].m: salt"
    result = reader.read(doc, [["p", "*", "m"]])
    assert result.values == [(["p", 0, "m"], "salt")] and "1 of the 2 values" in result.text


def test_a_cut_after_a_negative_slice_names_an_absolute_next():
    text = "".join(str(i % 10) for i in range(1000))
    first = reader.read({"s": text}, [["s", {"chars": [-500]}]], max_text=100)
    nxt = json.loads(first.text.split("next: ")[1].removesuffix("]"))
    assert nxt == ["s", {"chars": [600, 1000]}]
    assert reader.read({"s": text}, [nxt]).values[0][1] == text[600:]


def test_pointers_follow_rfc_6901_and_steps_are_strict():
    doc = {"a": {"0": "zero", "": "empty", "۳": "persian"}, "l": [1, 2, 3], "*": "star"}
    assert reader.read(doc, "/a/0").values[0][1] == "zero"
    assert reader.read(doc, "/a/").values[0][1] == "empty"
    assert reader.read(doc, "/a/۳").values[0][1] == "persian"
    assert reader.parse_path("//a") == ["", "a"]
    assert reader.read(doc, "/l/1").values[0][1] == 2
    assert reader.read(doc, [[{"key": "*"}]]).values[0][1] == "star"
    for bad in (["l", [1]], ["l", "²"], ["l", [2, 0]]):
        assert "[error]" in reader.read(doc, [bad]).text
    with pytest.raises(ValueError):
        reader.read(doc, 0)


def test_scalars_that_do_not_fit_are_named_not_crashed_on():
    result = reader.read({"a": "x" * 50000, "b": 5}, [["a"], ["b"]], limit=100, count_tokens=len)
    assert result.tokens <= 100


def test_outlines_are_fast_and_small_on_hostile_shapes():
    nested = 0
    for _ in range(90):
        nested = [nested]
    started = time.monotonic()
    assert len(reader.outline(nested)) < 200
    assert len(reader.outline({"k" * 10000 + str(i): 1 for i in range(24)})) < 5000
    assert time.monotonic() - started < 1


def test_headings_need_a_space_and_skip_code():
    assert reader.outline("#tag\n```\n# not\n```\n## Real one ##\n").endswith("headings: Real one (line 4)")


def test_documents_must_be_plain_shallow_json():
    import decimal

    for bad in ({"x": decimal.Decimal("1")}, {"x": float("nan")}, {"x": {1, 2}}):
        with pytest.raises(ValueError):
            reader.check_document(bad)
    deep = 0
    for _ in range(reader.MAX_DEPTH + 1):
        deep = [deep]
    with pytest.raises(ValueError, match="deeper"):
        reader.check_document(deep)


# --- found by the final audit ----------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        'import #c\n"{d}/data" as $d; $d',
        'import#c\n"data" as $d {{search: "{d}"}}; $d',
        'include #c\n"{d}/data"; 1',
        '"\\(import "{d}/data" as $d; $d)"',
        'modulemeta',
    ],
)
def test_no_way_to_load_a_module(tmp_path, expression):
    (tmp_path / "data.json").write_text('{"secret": 1}')
    with pytest.raises(QueryError, match="not available"):
        reader.query({}, expression.format(d=tmp_path))
    assert reader.query({"import": 1}, ".import").text == "1"  # a key by that name is fine
    assert reader.query({}, '"import \\"x\\" here"').text == 'import "x" here'


def test_text_a_tokenizer_cannot_see_is_still_paid_for():
    import base64

    blob = base64.b64encode(bytes(range(256)) * 3000).decode().replace("+", "").replace("/", "").rstrip("=")
    result = reader.read({"img": blob}, "/img", limit=100)
    assert result.truncated and len(result.text) <= 100 * reader.CHARS_PER_TOKEN
    emoji = reader.read({"e": "😀" * 5000}, "/e", limit=100)
    assert len(emoji.text) <= 100 * reader.CHARS_PER_TOKEN


def test_a_huge_query_result_never_reaches_the_caller_whole():
    started = time.monotonic()
    text = reader.query({}, '"x" * 100000000')
    assert text.truncated and len(text.text) <= reader.DEFAULT_LIMIT * reader.CHARS_PER_TOKEN
    with pytest.raises(QueryError, match="bytes, over the"):
        reader.query({}, '[range(100) | "x" * 100000]')
    assert time.monotonic() - started < 10


def test_patterns_and_sizes_that_would_take_minutes_are_refused():
    with pytest.raises(QueryError, match="too large to run quickly"):
        reader.grep({"t": "a" * 1000}, ".{999}" * 10 + "b")
    with pytest.raises(ValueError, match="max_matches"):
        reader.grep(BOOK, "e", max_matches=5000)
    with pytest.raises(ValueError, match="paths in one read"):
        reader.read(BOOK, [["pages"]] * 200)
    started = time.monotonic()
    reader.grep(BOOK, "e", max_matches=1000)
    reader.read(BOOK, [["pages"]] * 100)
    assert time.monotonic() - started < 10


def test_text_that_is_not_valid_unicode_is_refused_cleanly():
    for call in (
        lambda: reader.read({"a": 1}, [["\ud800"]]),
        lambda: reader.read({"a": 1}, "/\udc00"),
        lambda: reader.grep({"a": "x"}, "\ud800"),
        lambda: reader.grep({"a": "x"}, "x", within=["\ud800"]),
        lambda: reader.query({}, '"\ud800"'),
        lambda: reader.check_document({"a": "\ud800"}),
    ):
        with pytest.raises(ValueError):
            call()


def test_deep_query_output_and_odd_arguments_raise_query_or_value_errors():
    with pytest.raises(QueryError, match="nested too deeply"):
        reader.query({}, "reduce range(1000) as $i (0; [.])")
    long_expression = "1" + " + 1" * 40000  # past what a command line holds
    assert reader.query({}, long_expression).text == "40001"
    with pytest.raises(QueryError):
        reader.query({}, ".a\x00")
    for bad in ({"timeout": float("nan")}, {"timeout": 0}, {"memory_mb": -1}, {"memory_mb": None}):
        with pytest.raises(ValueError):
            reader.query({}, ".", **bad)
