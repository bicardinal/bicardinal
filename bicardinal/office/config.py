from __future__ import annotations

from dataclasses import dataclass

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# gpt-6-luna is the cheapest current model: $0.10/$0.50 per 1M tokens
# short-context, and it takes images, so it is the default for both jobs.
DEFAULT_SUMMARIZER_MODEL = "gpt-6-luna"
DEFAULT_IMAGE_MODEL = "gpt-6-luna"
DEFAULT_TRANSCRIBE_MODEL = "whisper-1"
DEFAULT_OCR_MODEL = "mistral-ocr-latest"


@dataclass
class Config:
    # chunking
    chunk_size: int = 512
    overlap: float = 0.1
    # "windows" cuts every chunk_size tokens, overlapping. "passages" cuts at
    # headings, paragraphs and sentences, across pages, at up to chunk_size
    # tokens and without overlap.
    chunking: str = "windows"

    # spreadsheets: describe each run of rows with the summarizer (billed), or
    # index the row text as its own description (free)
    sheet_summarize: bool = False

    # ocr
    ocr_model: str = DEFAULT_OCR_MODEL

    # image
    image_model: str = DEFAULT_IMAGE_MODEL

    # transcribe
    transcribe_model: str = DEFAULT_TRANSCRIBE_MODEL

    # embedder
    embed_provider: str = "sentence-transformers"  # or "voyage"
    embed_output_dimension: int | None = None
    embed_model: str = DEFAULT_EMBED_MODEL
    embed_batch_size: int = 64
    embed_device: str | None = None
    embed_doc_prompt: str | None = None
    embed_query_prompt: str | None = None

    # summarizer. With summarize off, ingest() calls it for nothing and each
    # chunk's own text is its description; describe() still works when called.
    summarize: bool = True
    summarizer_model: str = DEFAULT_SUMMARIZER_MODEL
    summarizer_max_concurrency: int = 8
    summarizer_reasoning_effort: str = "medium"
    summarizer_use_flex: bool = False # prefer OpenAI "flex"
    summarizer_flex_max_retries: int = 10 # transient-error retries at flex before standard
    summarizer_flex_backoff: float = 1.0 # initial backoff seconds; doubles each retry

    dual_encoding: bool = False  # doubles the index dim
    fusion_weight: float = 0.65  # query-time weight on the description half

    # index (HNSW)
    M: int = 16
    ef_construction: int = 200
    efs: int = 256
    build_n_threads: int = 1

    # stores
    shard_count: int = 1

    # keep a keyword index, for Collection.search_keywords. Decided when a
    # collection is created: one made without it stays without it.
    keywords: bool = False

    # search
    default_k: int = 10
    file_scope_threshold: float = 2.0
    n_jobs: int = 1  # parallel shard search; raise it when shard_count > 1


# What a collection is built with, kept in its embedding.json when it is
# created. Bicardinal.open opens a collection with these over the engine's own
# config, and Collection refuses a config that differs in any of them: its
# vectors, or where its chunks were cut, would not match the new ones.
# fusion_weight is not here: it only weighs a query, and each search can set it.
RECORDED = (
    "embed_provider",
    "embed_model",
    "embed_output_dimension",
    "embed_doc_prompt",
    "embed_query_prompt",
    "dual_encoding",
    "chunking",
    "chunk_size",
    "overlap",
    "keywords",
)
