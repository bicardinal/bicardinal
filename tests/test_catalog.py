from __future__ import annotations

import json
import shutil

import pytest

from bicardinal import DocumentNotFound
from bicardinal.text import normalize
from bicardinal.text import words
from test_documents import store  # noqa: F401


@pytest.fixture
def col(store):  # noqa: F811
    c = store.create("c")
    yield c
    c.close()


def _add(col, filename, **entry):
    col.add_document(filename, {"x": 1})
    if entry:
        col.set_entry(filename, **entry)


def _names(page):
    return [e.filename for e in page.entries]


# --- listing -------------------------------------------------------------------------


def test_lists_in_the_order_added_and_falls_back_to_the_filename(col):
    _add(col, "b.json", title="Baking", description="Doughs", metadata={"author": "Gisslen"})
    _add(col, "a.json")
    page = col.catalog()
    assert (page.total, page.offset, page.next_offset) == (2, 0, None)
    first, second = page.entries
    assert (first.title, first.description, first.metadata) == ("Baking", "Doughs", {"author": "Gisslen"})
    assert (second.title, second.description, second.metadata) == ("a.json", None, {})


def test_an_empty_collection(col):
    assert col.catalog().entries == [] and col.catalog("x").total == 0
    assert col.catalog().next_offset is None


def test_limit_pages_through_everything_and_none_returns_all(col):
    for i in range(120):
        _add(col, f"{i}.json", title=f"Volume {i}")
    assert len(col.catalog().entries) == 50  # the default
    for query in (None, "volume"):
        seen, offset = [], 0
        while offset is not None:
            page = col.catalog(query, limit=50, offset=offset)
            assert page.total == 120 and len(page.entries) <= 50
            seen += _names(page)
            offset = page.next_offset
        everything = col.catalog(query, limit=None)
        assert seen == _names(everything) and len(set(seen)) == 120
        assert everything.next_offset is None
    past = col.catalog(offset=500)
    assert past.entries == [] and past.total == 120 and past.next_offset is None


@pytest.mark.parametrize("bad", [{"limit": 0}, {"limit": -1}, {"offset": -1}])
def test_refuses_a_limit_or_offset_that_means_nothing(col, bad):
    with pytest.raises(ValueError):
        col.catalog(**bad)


# --- searching -----------------------------------------------------------------------


def test_searches_title_description_metadata_and_filename_title_first(col):
    _add(col, "1.json", title="Sauces", description="With a note on bread")
    _add(col, "2.json", title="Bread")
    _add(col, "3.json", title="Pastry", metadata={"author": "Bread Society", "year": 1998})
    _add(col, "old_bread.json", title="Untitled")
    _add(col, "5.json", title="Knives")
    page = col.catalog("bread")
    assert _names(page)[0] == "2.json"
    assert sorted(_names(page)) == ["1.json", "2.json", "3.json", "old_bread.json"]
    assert _names(col.catalog("1998")) == ["3.json"]
    assert col.catalog("zebra").total == 0 and col.catalog("?!").total == 0


def test_a_rare_word_outweighs_common_ones(col):
    for i in range(20):
        _add(col, f"{i}.json", title=f"The complete guide to cooking {i}")
    _add(col, "x.json", title="Viennoiserie")
    assert _names(col.catalog("the complete guide viennoiserie", limit=1)) == ["x.json"]


def test_whole_words_come_before_parts_and_short_words_do_not_match_inside(col):
    _add(col, "1.json", title="Starters")
    _add(col, "2.json", title="Artisan baking")
    _add(col, "3.json", title="The Art of Baking")
    assert _names(col.catalog("art")) == ["3.json", "2.json", "1.json"]
    assert col.catalog("ar").total == 2  # the starts of words, not st-ar-ters


def test_the_shorter_of_two_equal_titles_comes_first(col):
    _add(col, "1.json", title="Bread Baking for Professionals")
    _add(col, "2.json", title="Bread")
    assert _names(col.catalog("bread")) == ["2.json", "1.json"]


@pytest.mark.parametrize(
    ("title", "query"),
    [
        ("Sauce Béchamel", "bechamel"),
        ("CAFÉ", "café"),
        ("طَرِيقَةُ إِعْدَادِ الخُبْزِ", "طريقه اعداد الخبز"),
        ("وصفات المطبخ", "مطبخ"),
        ("أنواع الأرز", "انواع ارز"),
        ("شیرینی‌های خانگی", "شيريني هاي خانگي"),
        ("کتاب‌های آشپزی", "كتاب"),
        ("جلد ۱۲", "12"),
        ("日本料理の基本", "料理"),
        ("हिन्दी व्यंजन", "व्यंजन"),
    ],
)
def test_spellings_of_the_same_word_match(col, title, query):
    _add(col, "other.json", title="Knives")
    _add(col, "x.json", title=title)
    assert _names(col.catalog(query)) == ["x.json"]


def test_marks_that_spell_a_word_are_kept():
    assert normalize("がく") != normalize("かく")
    assert normalize("कि") != normalize("कु")
    assert words("Crème brûlée, 2nd_ed.") == ["creme", "brulee", "2nd", "ed"]


# --- changing entries ----------------------------------------------------------------


def test_only_what_is_given_changes_and_none_removes(col):
    _add(col, "a.json", title="One", description="First", metadata={"year": 1})
    col.set_entry("a.json", title="Two")
    entry = col.catalog().entries[0]
    assert (entry.title, entry.description, entry.metadata) == ("Two", "First", {"year": 1})
    col.set_entry("a.json", title=None, description=None, metadata=None)
    entry = col.catalog().entries[0]
    assert (entry.title, entry.description, entry.metadata) == ("a.json", None, {})
    assert col.catalog("one").total == 0


def test_files_may_share_a_title(col):
    _add(col, "1.json", title="Cookbook", metadata={"volume": 1})
    _add(col, "2.json", title="Cookbook", metadata={"volume": 2})
    assert _names(col.catalog("cookbook")) == ["1.json", "2.json"]


def test_refuses_an_unknown_file_and_values_it_cannot_keep(col):
    with pytest.raises(DocumentNotFound):
        col.set_entry("missing.json", title="x")
    _add(col, "a.json")
    for bad in ({"title": 3}, {"description": ["x"]}, {"metadata": {"a": [1]}}, {"metadata": {"a": float("nan")}}):
        with pytest.raises(ValueError):
            col.set_entry("a.json", **bad)
    assert col.catalog().entries[0].title == "a.json"


def test_an_entry_goes_with_its_file_and_survives_reopening(store):  # noqa: F811
    col = store.create("c")
    _add(col, "a.json", title="Old")
    _add(col, "b.json", title="Kept")
    col.delete("a.json")
    _add(col, "a.json")  # the same name again starts without the old title
    col.close()
    with store.open("c") as col:
        assert [(e.filename, e.title) for e in col.catalog().entries] == [("b.json", "Kept"), ("a.json", "a.json")]


def test_a_collection_made_before_entries_existed_opens(store, tmp_path):  # noqa: F811
    col = store.create("c")
    col.ingest("manual.json", json.dumps({"a": 1}).encode(), index=False)
    col.close()
    shutil.rmtree(tmp_path / "data" / "c" / "entries")
    with store.open("c") as col:
        assert _names(col.catalog("manual")) == ["manual.json"]
        col.set_entry("manual.json", title="Manual")
        assert col.catalog().entries[0].title == "Manual"


def test_indexed_files_are_listed_too_and_search_is_untouched(store):  # noqa: F811
    with store.create("c") as col:
        col.init("build")
        col.ingest("notes.md", b"We ship in 3 days.")
        col.set_entry("notes.md", title="Shipping policy")
        assert col.finalize() == {}
        assert _names(col.catalog("policy")) == ["notes.md"]
        assert col.search("ship", k=1)[0].filename == "notes.md"
