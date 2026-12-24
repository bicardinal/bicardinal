import numpy as np
import pytest

from bicardinal.collection import Collection
from bicardinal.office.config import Config
from test_prepared import QueriesOnly
from test_prepared import vector


@pytest.fixture
def make(tmp_path):
    made = []

    def build(name="c", **config):
        made.append(Collection(tmp_path / name, config=Config(**config), embedder=QueriesOnly(), summarizer=None, router=None))
        return made[-1]

    yield build
    for c in made:
        c.close()


def texts_of(f, n=9):
    return [f"orchard {f}, row {i}: prune the pear trees" for i in range(n)]


def fill(col, files=range(8), mode="build", n=9):
    col.init(mode)
    for f in files:
        texts = texts_of(f, n)
        col.ingest_prepared(f"orchard{f}.md", texts, vectors=np.array([vector(t) for t in texts]))
    assert col.finalize() == {}


def worked_out(col, q, by):
    """Every file's distance, from its chunks' texts, which the vectors are made from."""
    out = []
    for f in col._catalog.get_files():
        chunks = col.read_chunks(f)
        if not chunks:
            continue
        v = vector(chunks[0].raw_text) if by == "opening" else sum(vector(c.raw_text) for c in chunks)
        out.append((f, 0.5 * (1 - float(v @ q) / float(np.linalg.norm(v)))))
    return sorted(out, key=lambda x: x[1])


def same(hits, expected):
    assert [h.filename for h in hits] == [f for f, _ in expected]
    assert [h.score for h in hits] == pytest.approx([d for _, d in expected], abs=1e-5)


@pytest.mark.parametrize("shards", [1, 3])
def test_files_by_their_profile_and_their_opening(make, shards):
    col = make(shard_count=shards)
    fill(col)
    for q in (vector("pear trees"), sum(vector(t) for t in texts_of(3)) / 9, vector(texts_of(5)[0])):
        q = q / np.linalg.norm(q)
        for by in ("profile", "opening"):
            same(col.search_files(q, 100, by=by), worked_out(col, q, by))
            same(col.search_files(q, 3, by=by), worked_out(col, q, by)[:3])
    assert col.search_files(vector(texts_of(5)[0]), 1, by="opening")[0].filename == "orchard5.md"


def test_the_best_chunk_is_the_files_nearest(make):
    col = make()
    fill(col)
    q = vector("pear trees")
    for hit in col.search_files(q, 8):
        [best] = col.search_in_files(q, hit.filename, 1)
        assert hit.best_chunk.chunk_id == best.chunk_id and hit.best_chunk.filename == hit.filename


def test_kept_up_to_date_through_additions_deletions_and_optimize(make):
    col = make()
    fill(col, files=range(4))
    fill(col, files=range(4, 7), mode="insert")
    col.delete("orchard2.md")
    q = vector("pear trees")
    same(col.search_files(q, 100), worked_out(col, q, "profile"))
    assert "orchard2.md" not in {h.filename for h in col.search_files(q, 100, by="opening")}
    col.init("insert")  # the same name again, with other text
    texts = [f"vineyard row {i}: tie the vines" for i in range(4)]
    col.ingest_prepared("orchard2.md", texts, vectors=np.array([vector(t) for t in texts]))
    col.finalize()
    same(col.search_files(q, 100), worked_out(col, q, "profile"))
    col.optimize(force=True)
    same(col.search_files(q, 100, by="opening"), worked_out(col, q, "opening"))


def test_long_files_are_read_a_part_at_a_time(make, monkeypatch):
    monkeypatch.setattr(Collection, "_VECTORS_AT_ONCE", 4)
    col = make()
    fill(col, files=range(3), n=11)
    q = vector("pear trees")
    for by in ("profile", "opening"):
        same(col.search_files(q, 100, by=by), worked_out(col, q, by))


def test_a_collection_made_without_file_vectors_gets_them(make, tmp_path):
    col = make("old")
    fill(col)
    col._files.destroy()  # as if made before file vectors existed
    col.close()
    col = make("old")
    q = vector("pear trees")
    assert col.search_files(q) == []
    assert col.search("pear trees", 3)  # the rest works as before
    col.optimize()
    same(col.search_files(q, 100), worked_out(col, q, "profile"))


def test_edges(make):
    col = make()
    assert col.search_files("anything") == []
    fill(col, files=range(2))
    with pytest.raises(ValueError):
        col.search_files("anything", by="middle")
    assert len(col.search_files("anything", 10)) == 2
