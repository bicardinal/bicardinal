import numpy as np
import pytest

from bicardinal.collection import Collection
from bicardinal.office.config import Config
from bicardinal.store import index as index_module
from test_prepared import QueriesOnly
from test_prepared import vector


class Counting(QueriesOnly):
    asked = 0

    def embed_query(self, text):
        Counting.asked += 1
        return vector(text)


@pytest.fixture
def make(tmp_path):
    made = []
    Counting.asked = 0

    def build(name="c", **config):
        made.append(
            Collection(tmp_path / name, config=Config(**config), embedder=Counting(), summarizer=None, router=None)
        )
        return made[-1]

    yield build
    for c in made:
        c.close()


def fill(col, files=12, chunks=40, mode="build", first=0):
    """Files of which each has a chunk near every query of ``question``."""
    col.init(mode)
    for f in range(first, first + files):
        texts = [f"recipe {f}, step {i}: stir until thick" for i in range(chunks)]
        col.ingest_prepared(f"recipe{f}.md", texts, vectors=np.array([vector(t) for t in texts]))
    assert col.finalize() == {}


def nearest(chunks, query, k):
    """Worked out from the texts, which the vectors are made from."""
    q = vector(query)
    d = {c.chunk_id: 0.5 * (1 - float(vector(c.raw_text) @ q)) for c in chunks}
    return sorted(d.items(), key=lambda x: x[1])[:k]


def same(hits, expected):
    assert [h.chunk_id for h in hits] == [i for i, _ in expected]
    assert [h.score for h in hits] == pytest.approx([d for _, d in expected], abs=1e-5)


@pytest.mark.parametrize("shards", [1, 3])
def test_ranks_the_given_chunks_and_misses_none(make, shards):
    col = make(shard_count=shards, efs=1)  # the breadth of the graph search has no say
    fill(col)
    every = [c for f in range(12) for c in col.read_chunks(f"recipe{f}.md")]
    some = every[::7]
    for query in ("how thick is it?", "when to stir"):
        for k in (1, 10, 500):
            same(col.search_among(query, [c.chunk_id for c in some], k), nearest(some, query, k))
        same(col.search_among(vector(query), [c.chunk_id for c in some], 5), nearest(some, query, 5))
    hit = col.search_among("how thick is it?", [every[90].chunk_id])[0]
    assert (hit.filename, hit.chunk_index, hit.raw_text) == ("recipe2.md", 10, every[90].raw_text)


def test_a_search_in_a_file_misses_nothing(make):
    col = make(efs=1)
    fill(col)
    for f in (0, 5, 11):
        chunks = col.read_chunks(f"recipe{f}.md")
        same(col.search_in_files("when to stir", f"recipe{f}.md", k=100), nearest(chunks, "when to stir", 100))
    two = col.read_chunks("recipe3.md") + col.read_chunks("recipe1.md")
    same(col.search_in_files("when to stir", ["recipe3.md", "recipe1.md"], k=7), nearest(two, "when to stir", 7))


def test_per_file_takes_at_most_so_many_from_each_file(make):
    col = make()
    fill(col)
    names = [f"recipe{f}.md" for f in (2, 6, 9)]
    for per_file, k in ((1, 3), (2, 5), (3, 30), (40, 10)):
        want = []
        for name in names:
            want += nearest(col.read_chunks(name), "when to stir", per_file)
        want = sorted(want, key=lambda x: x[1])[:k]
        got = col.search_in_files("when to stir", names, k, per_file=per_file)
        assert sorted(h.chunk_id for h in got) == sorted(i for i, _ in want)
        assert [h.score for h in got] == sorted(h.score for h in got)
        assert max(sum(h.filename == n for h in got) for n in names) <= per_file


def test_after_additions_deletions_and_optimize(make):
    col = make()
    fill(col, files=6)
    gone = [c.chunk_id for c in col.read_chunks("recipe2.md")]
    fill(col, files=2, mode="insert", first=6)
    col.delete("recipe2.md")

    def check():
        left = [c for f in (0, 1, 3, 4, 5, 6, 7) for c in col.read_chunks(f"recipe{f}.md")]
        ids = [c.chunk_id for c in left]
        same(col.search_among("when to stir", gone + ids + ids + ["ch_unknown"], 30), nearest(left, "when to stir", 30))
        assert col.search_among("when to stir", gone) == []
        same(col.search_in_files("when to stir", "recipe7.md", 9), nearest(col.read_chunks("recipe7.md"), "when to stir", 9))

    check()
    assert col.optimize(force=True)
    check()


def test_nothing_is_embedded_when_there_is_nothing_to_search(make):
    col = make()
    assert col.search_among("when to stir", ["ch_unknown"]) == []  # nothing built yet
    fill(col, files=1, chunks=3)
    assert col.search_among("when to stir", []) == []
    assert Counting.asked == 0
    with pytest.raises(TypeError):
        col.search_among("when to stir", col.read_chunks("recipe0.md")[0].chunk_id)
    with pytest.raises(ValueError):
        col.search_among(vector("when to stir")[:-1], ["ch_unknown"])


def settings(tmp_path, name):
    text = (tmp_path / name / "index.manifest").read_text()
    return {k: float(v) for k, v in (line.split("=", 1) for line in text.splitlines()) if k.endswith("_category_weight")}


def test_the_filename_has_no_part_in_the_distance(tmp_path):
    # Files of more chunks than ef_construction: with the filename in the
    # distance a chunk is linked to its own file only, and this finds about 85%.
    rng = np.random.default_rng(0)
    points, queries = rng.normal(size=(6000, 48)).astype(np.float32), rng.normal(size=(30, 48)).astype(np.float32)
    index = index_module.Index(tmp_path / "index", 48)
    index.init("build")
    for i, v in enumerate(points):
        index.ingest(str(i), v, f"recipe{i // 300}.md")
    index.finalize()
    cosine = queries @ (points / np.linalg.norm(points, axis=1, keepdims=True)).T
    found = [
        len({int(i) for i, _ in index.search_with_distance(q, 10, efs=64)} & set(want)) / 10
        for q, want in zip(queries, np.argsort(-cosine, axis=1)[:, :10].tolist())
    ]
    index.close()
    assert np.mean(found) > 0.9


def test_a_collection_made_with_the_filename_in_the_distance(make, tmp_path, monkeypatch):
    now = index_module._build_lexical_config

    def before():
        config = now()
        config.build_category_weight = config.search_category_weight = 1.0
        config.search_category_penalty = 1e8
        return config

    monkeypatch.setattr(index_module, "_build_lexical_config", before)
    col = make("old")
    fill(col, files=5)
    col.close()
    monkeypatch.setattr(index_module, "_build_lexical_config", now)
    col = make("old")
    fill(col, files=1, mode="insert", first=5)
    assert set(settings(tmp_path, "old").values()) == {1.0}
    for f in (0, 4, 5):
        chunks = col.read_chunks(f"recipe{f}.md")
        same(col.search_in_files("when to stir", f"recipe{f}.md", k=20), nearest(chunks, "when to stir", 20))
    assert col.search("when to stir", 5)
