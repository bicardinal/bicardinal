import numpy as np
import pytest

from bicardinal.collection import Collection
from bicardinal.office.config import Config
from bicardinal.office.exceptions import DuplicateDocument
from bicardinal.office.exceptions import EmbeddingModelMismatch
from bicardinal.office.exceptions import SettingsMismatch
from bicardinal.office.types import Usage

DIM = 16


class QueriesOnly:
    """An embedder that must not be asked for documents."""

    dim = DIM

    def embed_documents(self, texts):
        raise AssertionError("documents must not be embedded")

    def embed_query(self, text):
        return vector(text)

    def pop_usage(self):
        return Usage()


def vector(text):
    v = np.random.default_rng(list(text.encode())).normal(size=DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def vectors(texts):
    return np.array([vector(t) for t in texts])


def dish(name, n=5):
    texts = [f"{name}, step {i}: stir until thick" for i in range(n)]
    return f"{name}.md", texts


@pytest.fixture
def make(tmp_path):
    made = []

    def build(**config):
        settings = {"keywords": True, **config}
        made.append(
            Collection(tmp_path / "c", config=Config(**settings), embedder=QueriesOnly(), summarizer=None, router=None)
        )
        return made[-1]

    yield build
    for c in made:
        c.close()


def test_given_vectors_are_used_and_nothing_is_embedded(make):
    col = make()
    col.init("build")
    texts = ["melt the butter", "add the flour", "pour in the milk"]
    result = col.ingest_prepared("sauce.md", texts, vectors=vectors(texts) * 5)
    assert col.finalize() == {} and result.errors == [] and result.n_chunks == 3
    hit = col.search("add the flour", k=1)[0]
    assert (hit.raw_text, hit.description, hit.chunk_index) == ("add the flour", "add the flour", 1)
    assert hit.score == pytest.approx(0, abs=1e-5)
    assert col.search_keywords("butter")[0].raw_text == "melt the butter"


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((2, DIM)),
        np.ones((3, DIM + 1)),
        np.ones(DIM),
        np.zeros((3, DIM)),
        np.full((3, DIM), np.nan),
    ],
)
def test_vectors_that_do_not_fit_are_refused_before_anything_is_written(make, bad):
    col = make()
    col.init("build")
    with pytest.raises(ValueError):
        col.ingest_prepared("sauce.md", ["a", "b", "c"], vectors=bad)
    assert col.status().n_files == 0 and col.search_keywords("a") == []


def test_dual_encoding(make):
    col = make(dual_encoding=True)
    texts = ["melt the butter", "add the flour"]
    col.init("build")
    with pytest.raises(ValueError, match="dual_encoding"):
        col.ingest_prepared("a.md", texts, ["a summary", texts[1]], vectors=vectors(texts))
    col.ingest_prepared("a.md", texts, vectors=vectors(texts))
    col.finalize()
    assert col.search("add the flour", k=1)[0].raw_text == "add the flour"


def add(col, *names):
    col.init("insert")
    for name in names:
        filename, texts = dish(name)
        col.ingest_prepared(filename, texts, vectors=vectors(texts))
    assert col.finalize() == {}


def test_many_files_and_one_build(make):
    col = make()
    add(col, *(f"soup{i}" for i in range(30)))
    assert col.status().n_chunks == 150
    assert col.search("soup7, step 3: stir until thick", k=1)[0].filename == "soup7.md"


def test_vectors_can_be_read_from_disk(make, tmp_path):
    filename, texts = dish("soup")
    np.save(tmp_path / "v.npy", vectors(texts))
    col = make()
    col.init("build")
    col.ingest_prepared(filename, texts, vectors=np.load(tmp_path / "v.npy", mmap_mode="r"))
    col.finalize()
    assert col.search(texts[3], k=1)[0].chunk_index == 3


def test_optimize_refuses_while_files_are_staged(make):
    col = make()
    col.init("build")
    col.ingest_prepared("a.md", ["one"], vectors=np.ones((1, DIM)))
    with pytest.raises(RuntimeError, match="finalize"):
        col.optimize()
    col.finalize()
    assert col.optimize(force=True) is True


def test_optimize_merges_and_changes_no_result(make, tmp_path):
    col = make(M=8)
    assert col.optimize() is False and col.optimize(force=True) is False
    add(col, *(f"soup{i}" for i in range(40)))
    assert col.optimize() is False
    add(col, "stew")
    assert col.optimize() is False  # too little to be worth it
    add(col, *(f"bread{i}" for i in range(20)))
    col.delete("soup3.md")
    before = [h.chunk_id for h in col.search("bread4, step 1: stir until thick", k=5, efs=300)]
    delta = list((tmp_path / "c").rglob("*.delta"))
    assert delta and col.optimize() is True and not any(p.exists() for p in delta)
    assert [h.chunk_id for h in col.search("bread4, step 1: stir until thick", k=5, efs=300)] == before
    assert col.optimize() is False and col.optimize(force=True) is True
    assert all(h.filename != "soup3.md" for h in col.search("soup3, step 1: stir until thick", k=50, efs=300))
    assert col.search_keywords("bread4")[0].filename == "bread4.md"


def test_an_optimized_collection_opens_again(make):
    col = make()
    add(col, "soup")
    add(col, "bread")
    assert col.optimize() is True
    col.close()
    again = make()
    assert again.search("bread, step 2: stir until thick", k=1)[0].filename == "bread.md"
    with pytest.raises(DuplicateDocument):
        again.ingest_prepared("soup.md", ["x"], vectors=np.ones((1, DIM)))


def test_the_embedding_model_is_kept_with_the_collection(make):
    add(make(embed_model="intfloat/some-model"), "soup")
    assert make(embed_model="/srv/models/some-model").search("soup, step 1: stir until thick", k=1)
    with pytest.raises(EmbeddingModelMismatch, match="some-model.*other-model"):
        make(embed_model="intfloat/other-model")


def test_a_collection_without_recorded_settings_is_refused(make, tmp_path):
    add(make(embed_model="intfloat/some-model"), "soup")
    (tmp_path / "c" / "embedding.json").write_text('{"model": "intfloat/some-model"}')
    with pytest.raises(SettingsMismatch, match="build it again"):
        make(embed_model="intfloat/some-model")


def test_other_settings_than_the_recorded_ones_are_refused(make):
    add(make(), "soup")
    with pytest.raises(SettingsMismatch, match="dual_encoding False, not True"):
        make(dual_encoding=True)
    assert make(fusion_weight=0.2).status().n_files == 1  # a query weight only


