from __future__ import annotations

import shutil
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from mistralai.client import Mistral
from openai import OpenAI

from .collection import Collection
from .collection import CollectionStatus
from .collection import read_record
from .extractors.audio import AudioExtractor
from .extractors.base import ExtractBatch
from .extractors.base import join_documents
from .extractors.docx import DocxExtractor
from .extractors.image import ImageExtractor
from .extractors.pdf import PdfExtractor
from .extractors.router import Router
from .extractors.sheet import SheetExtractor
from .extractors.text import TextExtractor
from .office.config import DEFAULT_EMBED_MODEL
from .office.config import RECORDED
from .office.config import Config
from .office.exceptions import BicardinalError
from .office.exceptions import CollectionExists
from .office.exceptions import CollectionNotFound
from .office.exceptions import DocumentNotFound
from .office.exceptions import DocumentNotIndexed
from .office.exceptions import DocumentNotReadable
from .office.exceptions import DuplicateDocument
from .office.exceptions import EmptyFile
from .office.exceptions import ExtractionError
from .office.exceptions import EmbeddingModelMismatch
from .office.exceptions import EmbedderUnavailable
from .office.exceptions import SettingsMismatch
from .office.exceptions import KeywordsNotEnabled
from .office.exceptions import QueryError
from .office.exceptions import UnsupportedFileType
from .office.pricing import LONG_CONTEXT_INPUT_THRESHOLD
from .office.pricing import Cost
from .office.pricing import CostLine
from .office.pricing import UnknownRate
from .office.pricing import price
from .office.types import AddResult
from .office.types import CatalogEntry
from .office.types import CatalogPage
from .office.types import DocumentInfo
from .office.types import FileHit
from .office.types import Modality
from .office.types import SearchHit
from .office.types import Chunk
from .office.types import Span
from .office.types import Usage
from .reader import ReadResult
from .services.embedder import Embedder
from .services.embedder import make_embedder
from .services.passages import Passage
from .services.summarizer import Summarizer


class Bicardinal:
    """Owns a directory of collections and the shared models/clients they use."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        config: Config | None = None,
        openai_api_key: str | None = None,
        mistral_api_key: str | None = None,
        voyage_api_key: str | None = None,
    ) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        self._config = config or Config()

        openai_client = OpenAI(
            api_key=openai_api_key
        )  # shared across summarizer/image/audio
        mistral_client = Mistral(api_key=mistral_api_key)

        self._voyage_api_key = voyage_api_key
        # Embedders by what makes them differ, built once and shared by every
        # collection that needs the same one; the engine's own is built now.
        self._embedders: dict[tuple, Embedder] = {}
        self._embedders_lock = threading.Lock()
        self._embedder = self._embedder_for(self._config)

        self._summarizer = Summarizer(
            openai_client,
            self._config.summarizer_model,
            max_concurrency=self._config.summarizer_max_concurrency,
            reasoning_effort=self._config.summarizer_reasoning_effort,
            use_flex=self._config.summarizer_use_flex,
            flex_max_retries=self._config.summarizer_flex_max_retries,
            flex_backoff=self._config.summarizer_flex_backoff,
        )
        self._router = Router(
            {
                Modality.TEXT: TextExtractor(),
                Modality.DOCX: DocxExtractor(),
                Modality.SHEET: SheetExtractor(
                    chunk_size=self._config.chunk_size,
                    summarize=self._config.sheet_summarize,
                ),
                Modality.PDF: PdfExtractor(mistral_client, self._config.ocr_model),
                Modality.IMAGE: ImageExtractor(openai_client, self._config.image_model),
                Modality.AUDIO: AudioExtractor(
                    openai_client, self._config.transcribe_model
                ),
            }
        )

    def _collection_path(self, name: str) -> Path:
        if not name.lower().replace("_", "").isalnum():
            raise ValueError(
                f"invalid collection name. Only [A-z0-9_] are supported: {name!r}"
            )
        return self._root / name

    def _embedder_for(self, config: Config) -> Embedder:
        """The embedder a config names, made the first time it is asked for.
        A model that cannot run here (no key for its provider, or it will
        not load) raises EmbedderUnavailable."""
        if config.embed_provider == "voyage" and config.embed_model == DEFAULT_EMBED_MODEL:
            raise ValueError(
                "embed_provider='voyage' requires embed_model to be a Voyage model "
                "(e.g. 'voyage-4'); it is still the sentence-transformers default."
            )
        key = (
            config.embed_provider,
            config.embed_model,
            config.embed_output_dimension,
            config.embed_doc_prompt,
            config.embed_query_prompt,
        )
        with self._embedders_lock:
            if key not in self._embedders:
                try:
                    self._embedders[key] = make_embedder(
                        provider=config.embed_provider,
                        model=config.embed_model,
                        api_key=self._voyage_api_key,
                        batch_size=self._config.embed_batch_size,
                        output_dimension=config.embed_output_dimension,
                        device=self._config.embed_device,
                        doc_prompt=config.embed_doc_prompt,
                        query_prompt=config.embed_query_prompt,
                    )
                except Exception as e:
                    raise EmbedderUnavailable(
                        f"{config.embed_provider} model {config.embed_model!r} cannot run here: {e}"
                    ) from e
            return self._embedders[key]

    def _config_with(self, settings: dict) -> Config:
        unknown = sorted(set(settings) - set(RECORDED))
        if unknown:
            raise ValueError(
                f"not settings a collection is built with: {', '.join(unknown)};"
                f" those are {', '.join(RECORDED)}"
            )
        return replace(self._config, **settings)

    def _build_collection(self, path: Path, config: Config) -> Collection:
        return Collection(
            path,
            config=config,
            embedder=self._embedder_for(config),
            summarizer=self._summarizer,
            router=self._router,
        )

    def settings(self, name: str) -> dict:
        """The settings a collection was built with (office.config.RECORDED),
        so a caller can see what opening it needs before it does."""
        path = self._collection_path(name)
        if not self._is_collection(path):
            raise CollectionNotFound(name)
        return read_record(path)

    def _is_collection(self, path: Path) -> bool:
        return path.is_dir() and any(path.iterdir())  # exists, and has store files

    def extract_batches(
        self, data: bytes, *, start: int = 0, filename: str | None = None
    ) -> Iterator[ExtractBatch]:
        """Extract in pieces, yielding each as it lands with its own usage, so
        a caller can keep and bill what it has before the next piece runs and
        resume from ``start`` after a failure. A PDF yields one piece per
        page batch; every other type yields one piece. What a caller gets
        back from this is what ``Collection.chunk`` and ``describe`` take,
        and each piece's ``document``, put together by ``join_documents``,
        is what ``ingest_prepared`` and ``add_document`` store for reading.
        ``filename``, when given, helps read the file as ``ingest`` would:
        a ``.jsonl`` file is a list of records even when it holds one."""
        modality, _, suggested = self._router.detect(data)
        extractor = self._router._extractors[modality]
        if isinstance(extractor, PdfExtractor):
            yield from extractor.extract_batches(data, start=start)
            return
        if start == 0:
            result = extractor.extract(data, filename=filename or suggested)
            yield ExtractBatch(
                index=0,
                total=1,
                segments=list(result.segments),
                usage=result.usage,
                descriptions=result.prebuilt_descriptions,
                document=result.document,
                modality=result.modality,
            )

    def extract_text(self, file: str | Path | bytes) -> str:
        """
            hidden gem.
        """
        data = file if isinstance(file, bytes) else Path(file).read_bytes()
        result = self._router.extract(data)
        return "\n\n".join(seg for seg in result.segments if seg)

    def create(self, name: str, **settings) -> Collection:
        """A new, empty collection, built with the engine's config, or with
        ``settings`` over it: any of office.config.RECORDED, such as
        ``embed_provider="voyage", embed_model="voyage-4-large",
        embed_output_dimension=2048`` or ``chunking="passages"``. They are
        kept with the collection, and ``open`` uses them again."""
        path = self._collection_path(name)
        if path.exists():
            raise CollectionExists(name)
        return self._build_collection(path, self._config_with(settings))

    def open(self, name: str) -> Collection:
        """An existing collection, with the settings it was built with over
        the engine's config, and the embedder they name. A collection whose
        model cannot run here raises EmbedderUnavailable; one built before
        its settings were kept raises SettingsMismatch."""
        path = self._collection_path(name)
        if not self._is_collection(path):
            raise CollectionNotFound(name)
        return self._build_collection(path, self._config_with(read_record(path)))

    def list(self) -> list[str]:
        return sorted(p.name for p in self._root.iterdir() if self._is_collection(p))

    def delete(self, name: str) -> None:
        path = self._collection_path(name)
        if not self._is_collection(path):
            raise CollectionNotFound(name)
        try:
            col = self.open(name)  # one that cannot be opened is removed as files
        except Exception:
            shutil.rmtree(path, ignore_errors=True)
            return
        col.destroy()
        shutil.rmtree(path, ignore_errors=True)

    def destroy(self) -> None:
        for name in self.list():  # snapshot first, then mutate the filesystem
            self.delete(name)


__all__ = [
    "Bicardinal",
    "ExtractBatch",
    "join_documents",
    "CatalogEntry",
    "CatalogPage",
    "DocumentInfo",
    "ReadResult",
    "DocumentNotIndexed",
    "DocumentNotReadable",
    "QueryError",
    "KeywordsNotEnabled",
    "EmbeddingModelMismatch",
    "SettingsMismatch",
    "EmbedderUnavailable",
    "RECORDED",
    "Passage",
    "Collection",
    "Config",
    "CollectionStatus",
    "AddResult",
    "SearchHit",
    "FileHit",
    "Chunk",
    "Span",
    "Usage",
    "Cost",
    "CostLine",
    "price",
    "UnknownRate",
    "LONG_CONTEXT_INPUT_THRESHOLD",
    "Modality",
    "BicardinalError",
    "DuplicateDocument",
    "DocumentNotFound",
    "CollectionExists",
    "CollectionNotFound",
    "UnsupportedFileType",
    "EmptyFile",
    "ExtractionError",
]
