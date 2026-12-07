"""The local embedder hands the prompts it was given to the model."""

import numpy as np

from bicardinal.services import embedder as embedder_module


class FakeModel:
    """sentence-transformers' surface: encode_document and encode_query,
    which use the model's own prompts only when none is passed."""

    prompts = {}

    def __init__(self, name, device=None):
        self.seen = []

    def get_sentence_embedding_dimension(self):
        return 2

    def _encode(self, inputs, prompt=None, **_):
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        self.seen.append([(prompt or "") + t for t in texts])
        out = np.ones((len(texts), 2), dtype=np.float32)
        return out[0] if isinstance(inputs, str) else out

    def encode_document(self, inputs, prompt=None, **kwargs):
        return self._encode(inputs, prompt=prompt, **kwargs)

    def encode_query(self, inputs, prompt=None, **kwargs):
        return self._encode(inputs, prompt=prompt, **kwargs)


def _embedder(monkeypatch, **prompts):
    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeModel)
    return embedder_module.SentenceTransformerEmbedder("e5-like", **prompts)


def test_given_prompts_reach_the_model(monkeypatch):
    e = _embedder(monkeypatch, doc_prompt="passage: ", query_prompt="query: ")
    e.embed_documents(["a cold room"])
    e.embed_query("how cold")
    assert e._model.seen == [["passage: a cold room"], ["query: how cold"]]


def test_without_prompts_the_model_chooses(monkeypatch):
    e = _embedder(monkeypatch)
    e.embed_documents(["a cold room"])
    e.embed_query("how cold")
    assert e._model.seen == [["a cold room"], ["how cold"]]
