import numpy as np
import pytest

from bicardinal import Span
from bicardinal.collection import Collection
from bicardinal.office.config import Config
from test_prepared import QueriesOnly
from test_prepared import vector


@pytest.fixture
def col(tmp_path):
    c = Collection(tmp_path / "c", config=Config(), embedder=QueriesOnly(), summarizer=None, router=None)
    c.init("build")
    for f in range(3):
        texts = [f"garden {f}, row {i}: water the beans" for i in range(20)]
        c.ingest_prepared(f"garden{f}.md", texts, vectors=np.array([vector(t) for t in texts]))
    assert c.finalize() == {}
    yield c
    c.close()


def ids(col, f):
    return col._catalog.get_ids(f"garden{f}.md")


def shape(spans):
    return [(s.filename, s.start, s.end, [col_index(s, i) for i in s.hit_ids]) for s in spans]


def col_index(span, cid):
    return next(c.chunk_index for c in span.chunks if c.chunk_id == cid)


def test_a_hit_with_the_chunks_around_it(col):
    [span] = col.around([ids(col, 1)[7]], before=2, after=1)
    assert isinstance(span, Span)
    assert (span.filename, span.start, span.end) == ("garden1.md", 5, 8)
    assert [c.chunk_index for c in span.chunks] == [5, 6, 7, 8]
    assert span.text == "\n".join(f"garden 1, row {i}: water the beans" for i in range(5, 9))
    assert span.hit_ids == [ids(col, 1)[7]] and span.score is None


def test_stops_at_the_ends_of_a_file(col):
    first, last = col.around([ids(col, 0)[0], ids(col, 0)[19]], before=3, after=3)
    assert (first.start, first.end, last.start, last.end) == (0, 3, 16, 19)


def test_overlapping_and_touching_spans_are_joined(col):
    i = ids(col, 2)
    assert shape(col.around([i[5], i[7]])) == [("garden2.md", 4, 8, [5, 7])]
    assert shape(col.around([i[5], i[8]])) == [("garden2.md", 4, 9, [5, 8])]  # 4-6 and 7-9 touch
    assert shape(col.around([i[5], i[9]])) == [("garden2.md", 4, 6, [5]), ("garden2.md", 8, 10, [9])]


def test_a_span_that_grows_can_join_two_others(col):
    i = ids(col, 0)
    assert shape(col.around([i[2], i[8], i[5]])) == [("garden0.md", 1, 9, [2, 8, 5])]


def test_without_join_spans_may_overlap(col):
    i = ids(col, 0)
    assert shape(col.around([i[5], i[6]], join=False)) == [("garden0.md", 4, 6, [5]), ("garden0.md", 5, 7, [6])]


def test_spans_of_different_files_stay_apart_in_the_order_given(col):
    a, b = ids(col, 0), ids(col, 1)
    assert shape(col.around([b[3], a[3], b[4]])) == [("garden1.md", 2, 5, [3, 4]), ("garden0.md", 2, 4, [3])]


def test_first_gives_neighbours_only_to_the_first_hits(col):
    i = ids(col, 1)
    assert shape(col.around([i[2], i[10], i[15]], first=1)) == [
        ("garden1.md", 1, 3, [2]), ("garden1.md", 10, 10, [10]), ("garden1.md", 15, 15, [15])]
    # a later hit inside a widened span joins it
    assert shape(col.around([i[10], i[11]], first=1)) == [("garden1.md", 9, 11, [10, 11])]
    assert shape(col.around([i[10], i[12]], before=0, after=0)) == [("garden1.md", 10, 10, [10]), ("garden1.md", 12, 12, [12])]


def test_search_hits_keep_their_best_score(col):
    hits = col.search(vector("garden 1, row 9: water the beans"), 3)
    spans = col.around(hits, before=0, after=0)
    assert [s.score for s in spans] == [h.score for h in hits]
    joined = col.around([h for h in hits if h.filename == hits[0].filename], before=20, after=20)
    assert joined[0].score == min(h.score for h in hits if h.filename == hits[0].filename)


def test_repeats_unknown_and_deleted_ids_are_passed_over(col):
    i = ids(col, 0)
    gone = ids(col, 2)[4]
    col.delete("garden2.md")
    assert shape(col.around([i[3], "no such chunk", i[3], gone], before=0, after=0)) == [("garden0.md", 3, 3, [3])]
    assert col.around([]) == []


def test_reads_only_the_chunks_it_returns(col, monkeypatch):
    asked = []
    real = col._payload.get
    monkeypatch.setattr(col._payload, "get", lambda wanted: asked.extend(wanted) or real(wanted))
    col.around([ids(col, 1)[10]], before=1, after=1)
    assert set(asked) == set(ids(col, 1)[9:12])  # a bare id is first looked up to place it
    assert len(asked) == 4


@pytest.mark.parametrize("bad", [dict(before=-1), dict(after=1.5), dict(first=-2), dict(before=True)])
def test_wrong_arguments(col, bad):
    with pytest.raises(ValueError):
        col.around([ids(col, 0)[1]], **bad)


def test_one_string_is_refused(col):
    with pytest.raises(TypeError):
        col.around(ids(col, 0)[1])
