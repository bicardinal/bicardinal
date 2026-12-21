from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..extractors.router import Router
from ..services.chunking import chunk_text
from ..services.passages import Passage
from ..services.passages import split_passages
from ..services.embedder import Embedder
from ..services.embedder import fuse_documents
from ..services.embedder import normalized
from ..services.summarizer import Summarizer
from .config import Config
from .types import ChunkRecord
from .types import Usage

ProgressFn = Callable[[str, int, int], None]  # stage, done, total


def chunk_id_for(filename: str, chunk_index: int, raw_text: str) -> str:
    h = hashlib.sha256()
    h.update(filename.encode())
    h.update(b"\x00")
    h.update(str(chunk_index).encode())
    h.update(b"\x00")
    h.update(raw_text.encode())
    return "ch_" + h.hexdigest()


@dataclass
class IngestOutput:
    chunk_ids: list[str]
    vectors: np.ndarray  # (n, dim) float32, L2-normalized
    records: list[ChunkRecord]
    usage: Usage
    errors: list[str]
    document: Any = None  # the file's readable document; None stores none
    modality: str | None = None
    encoded: str | None = None  # the document's JSON, once checked


def chunk_segments(segments: list[str], *, config: Config) -> list[str]:
    """Window extracted text into the chunks that get described and indexed.
    Deterministic: the same text always chunks the same way, so text kept
    from an earlier run re-chunks identically on resume."""
    if config.chunking == "passages":
        return [p.text for p in passages_of(segments, config=config)]
    raw_texts: list[str] = []
    for seg in segments:
        raw_texts.extend(
            chunk_text(seg, chunk_size=config.chunk_size, overlap=config.overlap)
        )
    return raw_texts


def passages_of(segments: list[str], *, config: Config) -> list[Passage]:
    return split_passages(segments, max_size=config.chunk_size)


def build_from_parts(
    filename: str,
    raw_texts: list[str],
    descriptions: list[str],
    *,
    embedder: Embedder,
    config: Config,
    usage: Usage | None = None,
    errors: list[str] | None = None,
    on_progress: ProgressFn | None = None,
    document: Any = None,
    modality: str | None = None,
    passages: list[Passage] | None = None,
    vectors: np.ndarray | None = None,
) -> IngestOutput:
    """The last stage of ingestion from parts a caller already holds: embed
    and lay out the records. ``usage`` and ``errors`` are what producing the
    parts cost and what went wrong, carried through to the result;
    ``document`` is the file's readable document, stored with it.
    ``vectors``, one a chunk, take the place of embedding them here."""
    if len(raw_texts) != len(descriptions):
        raise ValueError("one description per chunk")
    if passages is not None and [p.text for p in passages] != raw_texts:
        raise ValueError("passages must be the chunks' own, in order")
    if vectors is not None:
        vectors = _checked_vectors(vectors, raw_texts, descriptions, embedder.dim, config)

    def progress(stage: str, done: int, total: int) -> None:
        if on_progress is not None:
            on_progress(stage, done, total)

    usage = usage if usage is not None else Usage()
    errors = list(errors or [])
    index_dim = embedder.dim * 2 if config.dual_encoding else embedder.dim
    out = _lay_out(
        filename, raw_texts, descriptions, embedder, config, usage, errors, index_dim, progress, passages, vectors
    )
    out.document, out.modality = document, modality
    return out


def build_chunks(
    filename: str,
    data: bytes,
    *,
    router: Router,
    embedder: Embedder,
    summarizer: Summarizer,
    config: Config,
    on_progress: ProgressFn | None = None,
) -> IngestOutput:
    def progress(stage: str, done: int, total: int) -> None:
        if on_progress is not None:
            on_progress(stage, done, total)

    extracted = router.extract(data, filename=filename)  # bytes -> raw text segments
    progress("extract", 1, 1)
    usage = extracted.usage
    errors: list[str] = []
    passages = None

    if (
        extracted.prebuilt_descriptions is not None
    ):  # image or spreadsheet: one chunk per segment, described already
        raw_texts = extracted.segments
        descriptions = extracted.prebuilt_descriptions
        progress("describe", len(raw_texts), len(raw_texts))
    else:  # text/docx/pdf/audio, or a summarized sheet: window, then summarize
        if config.chunking == "passages":
            passages = passages_of(extracted.segments, config=config)
            raw_texts = [p.text for p in passages]
        else:
            raw_texts = chunk_segments(extracted.segments, config=config)
        if config.summarize:
            descriptions, desc_usage, desc_errors = summarizer.describe(
                raw_texts, on_tick=lambda d, t: progress("describe", d, t)
            )
            usage = usage + desc_usage
            errors = [f"chunk {i}: {type(e).__name__}: {e}" for i, e in desc_errors]
        else:
            descriptions = list(raw_texts)
            progress("describe", len(raw_texts), len(raw_texts))

    index_dim = embedder.dim * 2 if config.dual_encoding else embedder.dim
    out = _lay_out(
        filename, raw_texts, descriptions, embedder, config, usage, errors, index_dim, progress, passages
    )
    out.document, out.modality = extracted.document, extracted.modality.value
    return out


def _checked_vectors(vectors, raw_texts, descriptions, dim, config) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (len(raw_texts), dim):
        raise ValueError(f"vectors must have the shape {(len(raw_texts), dim)}, one a chunk; got {vectors.shape}")
    if not np.isfinite(vectors).all() or not np.any(vectors, axis=1).all():
        raise ValueError("a vector is all zeros or holds a value that is not a number")
    if config.dual_encoding and descriptions != raw_texts:
        raise ValueError("with dual_encoding, vectors can only be given for chunks without a description of their own")
    return normalized(vectors)


def _raw_vectors(raw_texts, descriptions, desc_vecs, embedder):
    """The raw half of a dual vector. A chunk that is its own description, a
    sheet row or a chunk indexed without a summary, already has its vector:
    it is reused, not embedded again. Only the chunks whose description
    differs are embedded, so a file of self-described chunks costs one pass
    of the embedder, not two."""
    differ = [i for i, (raw, desc) in enumerate(zip(raw_texts, descriptions)) if raw != desc]
    if not differ:
        return desc_vecs
    if len(differ) == len(raw_texts):
        return embedder.embed_documents(raw_texts)
    raw_vecs = desc_vecs.copy()
    raw_vecs[differ] = embedder.embed_documents([raw_texts[i] for i in differ])
    return raw_vecs


def _lay_out(
    filename, raw_texts, descriptions, embedder, config, usage, errors, index_dim, progress, passages=None, vectors=None
) -> IngestOutput:
    if vectors is not None and raw_texts:
        if config.dual_encoding:
            vectors = fuse_documents(vectors, vectors)
    elif raw_texts:
        desc_vecs = embedder.embed_documents(descriptions)  # embed the DESCRIPTION
        if config.dual_encoding:  # also embed raw text; store both as one vector
            raw_vecs = _raw_vectors(raw_texts, descriptions, desc_vecs, embedder)
            vectors = fuse_documents(desc_vecs, raw_vecs)
        else:
            vectors = desc_vecs
    else:
        vectors = np.empty((0, index_dim), dtype=np.float32)
    usage = usage + embedder.pop_usage()  # hosted embedders bill per token
    progress("embed", len(raw_texts), len(raw_texts))

    chunk_ids = [chunk_id_for(filename, i, raw_texts[i]) for i in range(len(raw_texts))]
    records = [
        ChunkRecord(
            raw_text=raw_texts[i],
            description=descriptions[i],
            filename=filename,
            chunk_index=i,
        )
        for i in range(len(raw_texts))
    ]
    for record, p in zip(records, passages or []):
        record.start, record.end = p.start, p.end
        record.headings, record.table_header = p.headings, p.table_header
    return IngestOutput(
        chunk_ids=chunk_ids,
        vectors=vectors,
        records=records,
        usage=usage,
        errors=errors,
    )
