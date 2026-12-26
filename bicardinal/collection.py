from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from brinicle import KeywordIndex

from . import reader
from .reader import check_document
from .extractors.router import Router
from .office.config import RECORDED
from .office.config import Config
from .office.exceptions import EmbeddingModelMismatch
from .office.exceptions import DocumentNotFound
from .office.exceptions import DocumentNotIndexed
from .office.exceptions import DocumentNotReadable
from .office.exceptions import DuplicateDocument
from .office.exceptions import ExtractionError
from .office.exceptions import KeywordsNotEnabled
from .office.exceptions import SettingsMismatch
from .office.pipeline import IngestOutput
from .office.pipeline import ProgressFn
from .office.pipeline import build_chunks
from .office.pipeline import build_from_parts
from .office.pipeline import chunk_segments
from .office.pipeline import passages_of
from .office.types import AddResult
from .office.types import Modality
from .office.types import CatalogPage
from .office.types import DocumentInfo
from .office.types import FileHit
from .office.types import SearchHit
from .office.types import Chunk
from .office.types import Span
from .office.types import ChunkRecord
from .office.types import Usage
from .services.embedder import Embedder
from .services.embedder import fuse_query
from .services.passages import Passage
from .services.summarizer import Summarizer
from .store.catalog import FILES_KEY
from .store.catalog import Catalog
from .store.documents import DocumentStore
from .store.documents import StoredDocument
from .store.entries import EntryStore
from .store.entries import search_entries
from .store.index import Index
from .store.payload import PayloadStore
from .text import keywords as keyword_text


@dataclass
class _FailedDoc:
    filename: str
    output: IngestOutput
    error: str


@dataclass
class CollectionStatus:
    n_files: int
    n_chunks: int
    filenames: list[str]


def recorded(config: Config) -> dict:
    """What embedding.json keeps of a config: the settings a collection is
    built with (office.config.RECORDED)."""
    return {name: getattr(config, name) for name in RECORDED}


def read_record(path: Path) -> dict:
    """The settings a collection was built with, from its embedding.json.
    A collection made before they were all kept is refused: it is built
    again."""
    record = path / "embedding.json"
    kept = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    missing = [name for name in RECORDED if name not in kept]
    if missing:
        raise SettingsMismatch(
            f"{path.name!r} was built by a bicardinal that did not record its settings"
            f" ({', '.join(missing)}); build it again"
        )
    return {name: kept[name] for name in RECORDED}


def _check_settings(path: Path, config: Config, is_new: bool) -> None:
    """Keep the settings of a new collection, and refuse to open one under
    others."""
    record = path / "embedding.json"
    if is_new:
        record.write_text(json.dumps(recorded(config), indent=1), encoding="utf-8")
        return
    kept, given = read_record(path), recorded(config)
    # The same model can be a folder here and "owner/name" elsewhere.
    if Path(kept["embed_model"]).name != Path(given["embed_model"]).name:
        raise EmbeddingModelMismatch(
            f"{path.name!r} was made with {kept['embed_model']!r} and cannot be searched"
            f" with {given['embed_model']!r}"
        )
    differ = [
        f"{name} {kept[name]!r}, not {given[name]!r}"
        for name in RECORDED
        if name != "embed_model" and kept[name] != given[name]
    ]
    if differ:
        raise SettingsMismatch(f"{path.name!r} was built with " + "; ".join(differ))


def _index_shards(path: Path) -> int | None:
    """The shard count an existing index was built with, from its manifest;
    None when there is no index yet."""
    manifest = path.parent / f"{path.name}.manifest"
    if not manifest.is_file():
        return None
    for line in manifest.read_text().splitlines():
        key, _, value = line.partition("=")
        if key == "n_shards":
            return int(value)
    return None


def _store_shards(path: Path) -> int | None:
    """The shard count an existing payload store was created with; None when
    there is no store yet."""
    manifest = path / "manifest.json"
    if not manifest.is_file():
        return None
    return int(json.loads(manifest.read_text())["shard_count"])


def _record_keywords(record: ChunkRecord) -> str:
    """What a chunk is found by: its text, and the headings and column names
    above it that its text does not repeat."""
    above = [h for h in (*(record.headings or []), record.table_header or "") if h not in record.raw_text]
    return keyword_text("\n".join([*above, record.raw_text]))


def _place(record: ChunkRecord) -> dict[str, Any]:
    return {
        "start": tuple(record.start) if record.start else None,
        "end": tuple(record.end) if record.end else None,
        "headings": record.headings,
        "table_header": record.table_header,
    }


def _check_name(filename: str) -> None:
    if not isinstance(filename, str) or not filename or filename == FILES_KEY:
        raise ValueError(f"not a usable filename: {filename!r}")
    try:
        filename.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("the filename holds text that is not valid Unicode") from None


def _check_modality(modality) -> str | None:
    if modality is None:
        return None
    try:
        return Modality(modality).value
    except ValueError:
        raise ValueError(
            f"unknown modality {modality!r}; one of {', '.join(m.value for m in Modality)}"
        ) from None


_KEEP: Any = object()  # an argument left out, where None means "remove"


def _check_entry_text(name: str, value: Any) -> None:
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name} must be text or None, not {type(value).__name__}")


def _check_metadata(metadata: Any) -> None:
    if metadata is None:
        return
    if not isinstance(metadata, dict) or not all(
        isinstance(k, str) and isinstance(v, (str, int, float, bool)) for k, v in metadata.items()
    ):
        raise ValueError("metadata must map text to text, numbers or booleans")


class Collection:
    def __init__(
        self,
        path: str | Path,
        *,
        config: Config,
        embedder: Embedder,
        summarizer: Summarizer,
        router: Router,
    ) -> None:
        if config.chunking not in ("windows", "passages"):
            raise ValueError(f"unknown chunking {config.chunking!r}; 'windows' or 'passages'")
        self._path = Path(path)
        self._path.mkdir(parents=True, exist_ok=True)
        is_new = not any(self._path.iterdir())
        _check_settings(self._path, config, is_new)
        self._config = config
        self._embedder = embedder
        self._summarizer = summarizer
        self._router = router

        self._dual_encoding = config.dual_encoding
        self._fusion_weight = config.fusion_weight
        vector_dim = embedder.dim * 2 if config.dual_encoding else embedder.dim
        # shard_count shapes what a collection creates. A store that already
        # exists is fixed at the count it was built with, which brinicle
        # refuses to open under any other, so it is reopened at that count.
        self._index = Index(
            self._path / "index",
            vector_dim,
            M=config.M,
            ef_construction=config.ef_construction,
            ef_search=config.efs,
            n_shards=_index_shards(self._path / "index") or config.shard_count,
            build_n_threads=config.build_n_threads,
        )
        # One vector per file, made from its chunks' stored vectors: its mean
        # ("profile") and its first chunk ("opening"), for search_files.
        self._files = Index(
            self._path / "files",
            vector_dim,
            M=config.M,
            ef_construction=config.ef_construction,
            ef_search=config.efs,
            n_shards=1,
            build_n_threads=config.build_n_threads,
        )
        self._written: set[str] = set()  # files written since the last finalize

        self._payload = PayloadStore(
            self._path / "payload",
            shard_count=_store_shards(self._path / "payload") or config.shard_count,
        )
        self._catalog = Catalog(
            self._path / "catalog",
            shard_count=_store_shards(self._path / "catalog") or config.shard_count,
        )
        self._documents = DocumentStore(
            self._path / "documents",
            shard_count=_store_shards(self._path / "documents") or config.shard_count,
        )
        self._entries = EntryStore(
            self._path / "entries",
            shard_count=_store_shards(self._path / "entries") or config.shard_count,
        )
        self._keywords: KeywordIndex | None = None
        if (self._path / "keywords").is_dir() or (is_new and config.keywords):
            self._keywords = KeywordIndex().init(self._path / "keywords")
        self._failed: list[_FailedDoc] = []  # write failures, repaired at finalize
        self._usage = Usage()  # everything billed since this handle was opened
        self._staging = False  # between init and finalize

    def _write_document(
        self, filename: str, out: IngestOutput, *, upsert: bool = False
    ) -> None:
        for chunk_id, vector, record in zip(out.chunk_ids, out.vectors, out.records):
            self._index.ingest(chunk_id, vector, filename)
        if out.records:
            (self._payload.upsert if upsert else self._payload.insert)(
                dict(zip(out.chunk_ids, out.records))
            )
        if self._keywords is not None:
            # What an interrupted write of this file left behind goes first.
            self._keywords.delete(filename)
            self._keywords.add(
                out.chunk_ids, [_record_keywords(r) for r in out.records], group=filename
            )
        if out.document is not None:
            self._documents.put(
                filename, StoredDocument(out.modality, True, out.document), encoded=out.encoded
            )
        self._catalog.add_ids(filename, out.chunk_ids)  # last: the file now exists
        self._written.add(filename)

    def _project(self, hits: list[tuple[str, float]]) -> list[SearchHit]:
        if not hits:
            return []
        ids = [cid for cid, _ in hits]
        records = self._payload.get(ids)
        out: list[SearchHit] = []
        for (cid, dist), rec in zip(hits, records):
            if rec is None:  # id in index but missing payload — skip defensively
                continue
            out.append(
                SearchHit(
                    chunk_id=cid,
                    filename=rec.filename,
                    chunk_index=rec.chunk_index,
                    raw_text=rec.raw_text,
                    description=rec.description,
                    score=dist,
                    **_place(rec),
                )
            )
        return out

    def usage(self) -> Usage:
        """Everything billed through this handle: ingestion and queries both."""
        return self._usage

    def embed_query(self, query: str, *, fusion_weight: float | None = None) -> np.ndarray:
        """Embed a query once so it can be reused across several searches.

        The returned vector is already fused when ``dual_encoding`` is on, so it
        can be passed straight back to ``search``, ``search_in_files`` or
        ``most_similar_files`` in place of the string.
        """
        qvec = self._embedder.embed_query(query)
        self._usage = self._usage + self._embedder.pop_usage()  # queries bill too
        if not self._dual_encoding:
            return qvec
        w = fusion_weight if fusion_weight is not None else self._fusion_weight
        if not (0.0 <= w <= 1.0):
            raise ValueError("fusion_weight must be within [0, 1]")
        return fuse_query(qvec, w)

    def _embed_query(
        self, query: str | np.ndarray, fusion_weight: float | None
    ) -> np.ndarray:
        if isinstance(query, str):
            return self.embed_query(query, fusion_weight=fusion_weight)
        vec = np.asarray(query, dtype=np.float32)
        expected = self._embedder.dim * 2 if self._dual_encoding else self._embedder.dim
        if vec.shape != (expected,):
            raise ValueError(
                f"query vector has shape {vec.shape}, expected ({expected},); "
                "pass the output of embed_query()"
            )
        return vec

    def _taken(self, filename: str) -> bool:
        """In the collection, or staged and waiting for ``finalize`` to
        replay its write."""
        return self._catalog.has_file(filename) or any(f.filename == filename for f in self._failed)

    def _has_index(self) -> bool:
        """Whether anything has been built into the index yet. Not whether
        there are files: one added without indexing puts nothing there."""
        return any(self._catalog.get_ids(f) for f in self._catalog.get_files())

    def init(self, mode: str = "insert") -> None:
        """Open the index for staging: build | insert | upsert. Until
        something has been indexed there is nothing to insert into, so
        insert and upsert build instead."""
        if mode != "build" and not self._has_index():
            mode = "build"
        self._index.init(mode)
        self._staging = True

    def ingest(
        self,
        filename: str,
        data: bytes,
        *,
        index: bool = True,
        on_progress: ProgressFn | None = None,
    ) -> AddResult:
        """Add a file from its bytes. With ``index`` (the default) it is
        extracted, described, embedded and staged for ``finalize``, and can be
        searched by meaning and read. Without, it is only extracted and kept
        as a readable document, for ``read``, ``grep`` and ``query``: no
        description or embedding is made or paid for, and it is written at
        once, without ``init`` or ``finalize``."""
        if self._taken(filename):
            raise DuplicateDocument(filename)
        _check_name(filename)
        if not index:
            try:
                extracted = self._router.extract(data, filename=filename)
            except ExtractionError as e:
                self._usage = self._usage + e.usage
                raise
            if on_progress is not None:
                on_progress("extract", 1, 1)
            return self.add_document(
                filename,
                extracted.document,
                modality=extracted.modality.value,
                usage=extracted.usage,
            )
        try:
            out = build_chunks(
                filename,
                data,
                router=self._router,
                embedder=self._embedder,
                summarizer=self._summarizer,
                config=self._config,
                on_progress=on_progress,
            )
        except ExtractionError as e:  # what was billed before the failure
            self._usage = self._usage + e.usage
            raise
        return self._stage(filename, out, on_progress)

    def chunk(self, segments: list[str]) -> list[str]:
        """Window extracted text into chunks, as ``ingest`` would. Deterministic,
        so text kept from an earlier run chunks the same way on resume."""
        return chunk_segments(segments, config=self._config)

    def passages(self, segments: list[str]) -> list[Passage]:
        """The same chunks as ``chunk`` when ``chunking`` is "passages", each
        with its place and the headings above it, for ``ingest_prepared``."""
        return passages_of(segments, config=self._config)

    def describe(
        self,
        chunks: list[str],
        *,
        on_tick: Callable[[int, int], None] | None = None,
    ) -> tuple[list[str], Usage, list[str]]:
        """Describe chunks for indexing, as ``ingest`` would, for the chunks a
        caller still lacks a description for. Returns the descriptions in
        order, what it cost, and the errors, with the raw text standing in
        for a chunk whose description failed."""
        descriptions, usage, failures = self._summarizer.describe(chunks, on_tick=on_tick)
        self._usage = self._usage + usage
        return (
            descriptions,
            usage,
            [f"chunk {i}: {type(e).__name__}: {e}" for i, e in failures],
        )

    def ingest_prepared(
        self,
        filename: str,
        raw_texts: list[str],
        descriptions: list[str] | None = None,
        *,
        usage: Usage | None = None,
        errors: list[str] | None = None,
        on_progress: ProgressFn | None = None,
        document: Any = None,
        modality: str | None = None,
        passages: list[Passage] | None = None,
        vectors: np.ndarray | None = None,
    ) -> AddResult:
        """Add a file from chunks and descriptions the caller already holds,
        the way ``ingest`` adds one from bytes: embed, write, and stage for
        ``finalize``. For a caller that extracts and describes in steps of its
        own, keeping each as it lands, so a failure or a restart resumes from
        the last one instead of paying again. ``usage`` is what producing
        the parts cost; it is counted on this handle and returned.
        ``document`` is its readable document, as ``extract_batches`` yields
        it in pieces and ``join_documents`` puts them together; without one
        the file is searchable but not readable. ``passages`` are what
        ``passages()`` returned, when ``raw_texts`` are their texts; they give
        each chunk its place and headings.

        Without ``descriptions``, each chunk is its own. ``vectors``, one row
        a chunk, are used as they are and nothing is embedded or billed. They
        must come from the model this collection embeds its queries with:
        only their size can be checked."""
        if self._taken(filename):
            raise DuplicateDocument(filename)
        _check_name(filename)
        modality = _check_modality(modality)
        encoded = check_document(document) if document is not None else None
        out = build_from_parts(
            filename,
            raw_texts,
            raw_texts if descriptions is None else descriptions,
            embedder=self._embedder,
            config=self._config,
            usage=usage,
            errors=errors,
            on_progress=on_progress,
            document=document,
            modality=modality,
            passages=passages,
            vectors=vectors,
        )
        out.encoded = encoded
        return self._stage(filename, out, on_progress)

    def optimize(self, *, force: bool = False) -> bool:
        """Merge everything added or deleted since the index was last built
        into one graph, and compact the keyword index. Files added to an
        existing index go to a second, smaller graph that is built again at
        every ``finalize`` and searched beside the main one, so it is worth
        doing after large additions. It builds the whole graph again: without
        ``force``, only when a tenth or more has changed. Returns whether it
        did."""
        if self._staging:
            raise RuntimeError("optimize: call finalize() for what is staged first")
        merged = self._has_index() and self._index.optimize(force=force)
        if self._keywords is not None and (merged or force):
            self._keywords.optimize()
        self._update_file_vectors()
        if self._files.has_index:
            self._files.optimize(force=force)
        return merged

    _FILE_VECTORS = ("profile", "opening")
    _VECTORS_AT_ONCE = 4096  # chunk vectors read at a time, so a long file costs little memory

    def _update_file_vectors(self) -> None:
        """Make the vectors of the files written since the last time, and of
        any file that has chunks but no vector yet (a collection made before
        there were file vectors gets them all here). Embeds nothing."""
        files = self._catalog.get_files()
        todo = set(self._written)
        if self._files.has_index:
            have, _ = self._files.get_vectors([f"opening:{f}" for f in files])
            done = {key.split(":", 1)[1] for key in have}
        else:
            done = set()
        todo |= {f for f in files if f not in done}
        made = 0
        for f in [f for f in files if f in todo]:
            ids = self._catalog.get_ids(f)
            total, opening = None, None
            for at in range(0, len(ids), self._VECTORS_AT_ONCE):
                _, vectors = self._index.get_vectors(ids[at : at + self._VECTORS_AT_ONCE])
                if not len(vectors):
                    continue
                if opening is None:
                    opening = vectors[0]
                total = vectors.sum(axis=0) if total is None else total + vectors.sum(axis=0)
            if total is None:
                continue  # no indexed chunks: nothing to find it by
            if not made:
                self._files.init("upsert" if self._files.has_index else "build")
            self._files.ingest(f"profile:{f}", total, f)
            self._files.ingest(f"opening:{f}", opening, f)
            made += 1
        if made:
            self._files.finalize()
        self._written.clear()

    def add_document(
        self,
        filename: str,
        document: Any,
        *,
        modality: str | None = None,
        usage: Usage | None = None,
    ) -> AddResult:
        """Add a file as a readable document only, not indexed: what
        ``ingest(..., index=False)`` does, for a caller that extracted the
        file itself. ``usage`` is what extracting it cost. Written at once."""
        if self._taken(filename):
            raise DuplicateDocument(filename)
        _check_name(filename)
        modality = _check_modality(modality)
        if document is None:
            raise ValueError("document is None: give the file's readable document")
        usage = usage if usage is not None else Usage()
        self._usage = self._usage + usage  # extraction was paid for either way
        encoded = check_document(document)  # before anything is written
        self._documents.put(filename, StoredDocument(modality, False, document), encoded=encoded)
        self._catalog.add_ids(filename, [])  # last: the file now exists
        return AddResult(filename, 0, usage, [])

    def _stage(
        self, filename: str, out: IngestOutput, on_progress: ProgressFn | None
    ) -> AddResult:
        errors = list(out.errors)
        self._usage = self._usage + out.usage
        if out.document is not None and out.encoded is None:
            # Checked before anything is written: a document that cannot be
            # kept fails the same way every time, and must not leave vectors
            # behind for a replay that cannot succeed.
            try:
                out.encoded = check_document(out.document)
            except ValueError as e:
                out.document = None
                errors.append(f"readable document not stored: {e}")
        try:
            self._write_document(filename, out)
            if on_progress is not None:
                on_progress("write", len(out.records), len(out.records))
        except Exception as e:  # defer; finalize purges partial ids and replays
            self._failed.append(_FailedDoc(filename, out, str(e)))
            errors.append(f"write deferred to finalize: {e}")
        return AddResult(filename, len(out.records), out.usage, errors)

    def finalize(self, *, max_retries: int = 3) -> dict[str, str]:
        self._index.finalize()  # build everything staged in the normal pass
        retry = self._failed
        self._failed = []
        attempt = 0
        while retry and attempt < max_retries:
            attempt += 1
            self.init("upsert")  # replay overwrites partial entries by id
            still: list[_FailedDoc] = []
            for fd in retry:
                try:
                    self._catalog.delete_file(fd.filename)  # idempotent catalog replay
                    self._write_document(fd.filename, fd.output, upsert=True)
                except Exception as e:
                    fd.error = str(e)
                    still.append(fd)
            self._index.finalize()  # build the repair delta
            retry = still
        self._staging = False
        self._update_file_vectors()
        return {
            fd.filename: fd.error for fd in retry
        }  # terminal failures; {} = all repaired

    def search(
        self,
        query: str | np.ndarray,
        k: int | None = None,
        *,
        n_jobs: int | None = None,
        efs: int | None = None,
        fusion_weight: float | None = None,
    ) -> list[SearchHit]:
        if not self._has_index():
            return []
        k = k if k is not None else self._config.default_k
        n_jobs = n_jobs if n_jobs is not None else self._config.n_jobs
        efs = efs if efs is not None else self._config.efs
        qvec = self._embed_query(query, fusion_weight)
        hits = self._index.search_with_distance(qvec, k, n_jobs=n_jobs, efs=efs)
        return self._project(hits)

    def search_keywords(
        self,
        query: str,
        k: int | None = None,
        *,
        filenames: list[str] | None = None,
        rescore: int | float | None = None,
    ) -> list[SearchHit]:
        """The chunks that hold any word of ``query``, best first, in all
        files or only in ``filenames``. Case, accents, vowel marks and letter
        variants make no difference. Nothing is embedded or billed, and a
        file is found as soon as it is added, before ``finalize``.

        ``rescore`` is how many of the best chunks a large search scores
        again by every word of the query, as a number or as a fraction of
        those found; see ``brinicle.KeywordIndex.search``.

        Raises KeywordsNotEnabled for a collection without a keyword index."""
        if self._keywords is None:
            raise KeywordsNotEnabled("created without a keyword index; set Config(keywords=True) before creating one")
        if filenames is not None:
            self._check_searchable(filenames)
        hits = self._keywords.search(
            keyword_text(query, query=True),
            k if k is not None else self._config.default_k,
            groups=filenames,
            text_of=lambda ids: [None if r is None else _record_keywords(r) for r in self._payload.get(ids)],
            rescore=rescore,
        )
        return self._project([(chunk_id, -score) for chunk_id, score in hits])

    def search_among(
        self,
        query: str | np.ndarray,
        chunk_ids: list[str],
        k: int | None = None,
        *,
        fusion_weight: float | None = None,
    ) -> list[SearchHit]:
        """The ``k`` of the given chunks nearest to ``query``, best first.

        Each of them is compared with the query, so none is missed, whatever
        ``Config.efs`` is. Ids that are unknown, deleted or not finalized yet
        are passed over, and one given twice counts once."""
        if isinstance(chunk_ids, str):
            raise TypeError("chunk_ids must be a list of chunk ids, not one string")
        chunk_ids = list(chunk_ids)
        if not chunk_ids or not self._has_index():
            return []  # before the query is embedded: that is billed
        k = k if k is not None else self._config.default_k
        return self._project(self._index.search_among(self._embed_query(query, fusion_weight), chunk_ids, k))

    def _check_searchable(self, filenames: list[str]) -> None:
        missing = [f for f in filenames if not self._catalog.has_file(f)]
        if missing:
            raise DocumentNotFound(", ".join(missing))
        unindexed = [f for f in filenames if not self._indexed(f)]
        if unindexed:
            raise DocumentNotIndexed(", ".join(unindexed))

    def search_in_files(
        self,
        query: str | np.ndarray,
        filenames: list[str] | str,
        k: int | None = None,
        *,
        per_file: int | None = None,
        fusion_weight: float | None = None,
    ) -> list[SearchHit]:
        """The ``k`` chunks nearest to ``query`` among the chunks of
        ``filenames``, best first; a single name searches one file. Every chunk
        of them is compared, so none is missed. ``per_file`` takes at most that
        many from any one file; None sets no limit.

        Every name is checked before the query is embedded, so an unknown or
        unindexed file fails the whole call; a name given twice counts once."""
        if per_file is not None and (isinstance(per_file, bool) or not isinstance(per_file, int) or per_file < 1):
            raise ValueError("per_file must be a whole number from 1, or None for no limit")
        names = list(dict.fromkeys([filenames] if isinstance(filenames, str) else filenames))
        self._check_searchable(names)
        if not names or not self._has_index():
            return []
        k = k if k is not None else self._config.default_k
        qvec = self._embed_query(query, fusion_weight)
        limit = self._config.file_scope_threshold
        if per_file is None or per_file >= k:
            ids = [i for f in names for i in self._catalog.get_ids(f)]
            return self._project(self._index.search_among(qvec, ids, k, threshold=limit))
        found = []
        for f in names:
            found += self._index.search_among(qvec, self._catalog.get_ids(f), per_file, threshold=limit)
        return self._project(sorted(found, key=lambda hit: hit[1])[:k])

    def most_similar_files(
        self,
        query: str | np.ndarray,
        k: int | None = None,
        *,
        candidate_k: int = 100,
        n_jobs: int | None = None,
        efs: int | None = None,
        fusion_weight: float | None = None,
    ) -> list[FileHit]:
        if not self._has_index():
            return []
        k = k if k is not None else self._config.default_k
        n_jobs = n_jobs if n_jobs is not None else self._config.n_jobs
        efs = efs if efs is not None else self._config.efs
        qvec = self._embed_query(query, fusion_weight)
        hits = self._index.search_with_distance(
            qvec, candidate_k, n_jobs=n_jobs, efs=efs
        )
        best: dict[str, SearchHit] = {}
        for h in self._project(hits):
            if (
                h.filename not in best
            ):  # ascending distance -> first per file is its best
                best[h.filename] = h
        ranked = sorted(
            best.values(), key=lambda h: h.score
        )  # files by their best chunk
        return [
            FileHit(filename=h.filename, score=h.score, best_chunk=h)
            for h in ranked[:k]
        ]

    def search_files(
        self,
        query: str | np.ndarray,
        k: int | None = None,
        *,
        by: str = "profile",
        fusion_weight: float | None = None,
    ) -> list[FileHit]:
        """Files ranked by one vector each, made from the stored vectors of
        their chunks when they were written. ``by="profile"``: the mean of all
        of a file's chunks, what the file is about as a whole. ``by="opening"``:
        its first chunk, where a title, an author or an introduction usually
        is. Every file is compared, so none is missed. Each hit's
        ``best_chunk`` is the file's chunk nearest to ``query``. A file without
        indexed chunks has no vector and is not found."""
        if by not in self._FILE_VECTORS:
            raise ValueError(f"by must be one of {', '.join(self._FILE_VECTORS)}")
        files = self._catalog.get_files()
        if not files or not self._files.has_index:
            return []  # before the query is embedded: that is billed
        k = k if k is not None else self._config.default_k
        qvec = self._embed_query(query, fusion_weight)
        out = []
        for key, distance in self._files.search_among(qvec, [f"{by}:{f}" for f in files], k):
            filename = key.split(":", 1)[1]
            best = self._project(self._index.search_among(qvec, self._catalog.get_ids(filename), 1))
            if best:
                out.append(FileHit(filename=filename, score=distance, best_chunk=best[0]))
        return out

    def status(self) -> CollectionStatus:
        files = self._catalog.get_files()
        n_chunks = sum(len(self._catalog.get_ids(f)) for f in files)
        return CollectionStatus(n_files=len(files), n_chunks=n_chunks, filenames=files)

    def delete(self, filename: str) -> None:
        if not self._catalog.has_file(filename):
            raise DocumentNotFound(filename)
        ids = self._catalog.get_ids(filename)
        self._index.delete(ids)
        if self._files.has_index:
            self._files.delete([f"{kind}:{filename}" for kind in self._FILE_VECTORS])
        self._payload.delete(ids)
        if self._keywords is not None:
            self._keywords.delete(filename)
        self._documents.delete(filename)
        self._entries.delete(filename)
        self._catalog.delete_file(
            filename
        )  # catalog last: file stays consistent until purge completes

    def read_chunks(
        self,
        filename: str,
        *,
        start: int = 0,
        limit: int | None = None,
    ) -> list[Chunk]:
        if not self._catalog.has_file(filename):
            raise DocumentNotFound(filename)
        ids = self._catalog.get_ids(filename)
        records = self._payload.get(ids)
        chunks = [
            Chunk(
                chunk_id=cid,
                filename=rec.filename,
                chunk_index=rec.chunk_index,
                raw_text=rec.raw_text,
                description=rec.description,
                **_place(rec),
            )
            for cid, rec in zip(ids, records)
            if rec is not None
        ]
        chunks.sort(key=lambda c: c.chunk_index)
        stop = None if limit is None else start + limit
        return chunks[start:stop]

    def around(
        self,
        hits: list[SearchHit | str],
        before: int = 1,
        after: int = 1,
        *,
        first: int | None = None,
        join: bool = True,
    ) -> list[Span]:
        """Each hit with the ``before`` chunks just before it and the
        ``after`` chunks just after it in its file. Hits are search results or
        chunk ids; only the chunks returned are read, never a whole file.

        ``first`` gives neighbours only to the first so many hits; the others
        come alone. With ``join``, spans of one file that overlap or touch
        become one, so no chunk is returned twice. Spans come in the order of
        their first hit as given. A hit given twice counts once, and an id
        that is unknown or deleted is passed over."""
        if isinstance(hits, str):
            raise TypeError("hits must be a list of hits or chunk ids, not one string")
        for name, value in (("before", before), ("after", after)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a whole number from 0")
        if first is not None and (isinstance(first, bool) or not isinstance(first, int) or first < 0):
            raise ValueError("first must be a whole number from 0, or None for every hit")

        given: dict[str, tuple[str | None, int | None, float | None]] = {}
        for hit in hits:
            if isinstance(hit, str):
                given.setdefault(hit, (None, None, None))
            else:
                given.setdefault(hit.chunk_id, (hit.filename, hit.chunk_index, hit.score))
        unplaced = [cid for cid, (filename, _, _) in given.items() if filename is None]
        for cid, rec in zip(unplaced, self._payload.get(unplaced)):
            given[cid] = (rec.filename, rec.chunk_index, None) if rec is not None else (None, None, None)

        ids_of: dict[str, list[str]] = {}
        windows: list[tuple[str, int, int, str, float | None]] = []  # file, first and last position, hit, score
        for n, (cid, (filename, index, score)) in enumerate(given.items()):
            if filename is None:
                continue
            if filename not in ids_of:
                ids_of[filename] = self._catalog.get_ids(filename) if self._catalog.has_file(filename) else []
            ids = ids_of[filename]
            if index is None or not 0 <= index < len(ids) or ids[index] != cid:
                if cid not in ids:
                    continue
                index = ids.index(cid)
            wide = first is None or n < first
            lo, hi = (max(0, index - before), min(len(ids) - 1, index + after)) if wide else (index, index)
            windows.append((filename, lo, hi, cid, score))

        groups: list[list] = []  # [file, lo, hi, hit ids, scores]
        for filename, lo, hi, cid, score in windows:
            into = None
            if join:
                into = next((g for g in groups if g[0] == filename and lo <= g[2] + 1 and g[1] <= hi + 1), None)
            if into is None:
                groups.append([filename, lo, hi, [cid], [score]])
                continue
            into[1], into[2] = min(into[1], lo), max(into[2], hi)
            into[3].append(cid)
            into[4].append(score)
            if join:  # a widened span may now reach another one of the same file
                for other in [g for g in groups if g is not into and g[0] == filename]:
                    if other[1] <= into[2] + 1 and into[1] <= other[2] + 1:
                        into[1], into[2] = min(into[1], other[1]), max(into[2], other[2])
                        into[3] += other[3]
                        into[4] += other[4]
                        groups.remove(other)

        wanted = list(dict.fromkeys(i for g in groups for i in ids_of[g[0]][g[1] : g[2] + 1]))
        records = dict(zip(wanted, self._payload.get(wanted)))
        order = {cid: n for n, cid in enumerate(given)}
        spans = []
        for filename, lo, hi, hit_ids, scores in groups:
            chunks = [
                Chunk(
                    chunk_id=i,
                    filename=rec.filename,
                    chunk_index=rec.chunk_index,
                    raw_text=rec.raw_text,
                    description=rec.description,
                    **_place(rec),
                )
                for i in ids_of[filename][lo : hi + 1]
                if (rec := records.get(i)) is not None
            ]
            known = [s for s in scores if s is not None]
            hit_ids = sorted(hit_ids, key=order.get)
            start, end = (chunks[0].chunk_index, chunks[-1].chunk_index) if chunks else (lo, hi)
            spans.append(Span(filename, start, end, chunks, hit_ids, min(known) if known else None))
        return sorted(spans, key=lambda s: order[s.hit_ids[0]])

    # --- catalog ------------------------------------------------------------

    def catalog(
        self, query: str | None = None, *, limit: int | None = 50, offset: int = 0
    ) -> CatalogPage:
        """What is in the collection: each file with its title, and its
        description and metadata where it was given them. Without a ``query``,
        every file in the order it was added. With one, the files that hold
        any of its words in those fields or the filename, best first; case,
        accents, vowel marks and letter variants make no difference.

        At most ``limit`` entries are returned, starting at ``offset``; None
        returns them all. ``total`` on the result says how many there are.
        This searches what files are called, not what they say: for that, see
        ``search`` and ``most_similar_files``."""
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1, or None for every entry")
        if offset < 0:
            raise ValueError("offset must not be negative")
        stop = None if limit is None else offset + limit
        files = self._catalog.get_files()
        if query is None or not query.strip():
            return CatalogPage(self._entries.get(files[offset:stop]), len(files), offset)
        found = search_entries(self._entries.get(files), query)
        return CatalogPage(found[offset:stop], len(found), offset)

    def set_entry(
        self,
        filename: str,
        *,
        title: str | None = _KEEP,
        description: str | None = _KEEP,
        metadata: dict[str, str | int | float | bool] | None = _KEEP,
    ) -> None:
        """Say what a file is, for ``catalog``. Only what is given changes,
        and None removes it; ``metadata`` is replaced whole. Written at once,
        and the file is not indexed again."""
        if not self._taken(filename):
            raise DocumentNotFound(filename)
        changes = {}
        if title is not _KEEP:
            _check_entry_text("title", title)
            changes["title"] = title
        if description is not _KEEP:
            _check_entry_text("description", description)
            changes["description"] = description
        if metadata is not _KEEP:
            _check_metadata(metadata)
            changes["metadata"] = metadata
        if changes:
            self._entries.update(filename, changes)

    # --- documents ----------------------------------------------------------

    def _indexed(self, filename: str) -> bool:
        meta = self._documents.meta(filename)
        return True if meta is None else meta[1]  # no document: added by ingest_prepared without one

    def info(self, filename: str) -> DocumentInfo:
        """How a file was added: its modality, whether it is searchable by
        meaning, and whether it is readable."""
        if not self._catalog.has_file(filename):
            raise DocumentNotFound(filename)
        meta = self._documents.meta(filename)
        return DocumentInfo(
            filename=filename,
            modality=None if meta is None else meta[0],
            indexed=True if meta is None else meta[1],
            readable=meta is not None,
            n_chunks=len(self._catalog.get_ids(filename)),
        )

    def documents(self) -> list[DocumentInfo]:
        """Every file, in the order it was added, with ``info`` for each."""
        out = []
        for f in self._catalog.get_files():
            meta = self._documents.meta(f)
            out.append(
                DocumentInfo(
                    filename=f,
                    modality=None if meta is None else meta[0],
                    indexed=True if meta is None else meta[1],
                    readable=meta is not None,
                    n_chunks=len(self._catalog.get_ids(f)),
                )
            )
        return out

    def document(self, filename: str) -> Any:
        """A file's readable document, whole: a tree of plain JSON values.
        Read-only: it may be shared with later calls."""
        if not self._catalog.has_file(filename):
            raise DocumentNotFound(filename)
        stored = self._documents.get(filename)
        if stored is None:
            raise DocumentNotReadable(filename)
        return stored.document

    def outline(self, filename: str) -> str:
        """A few lines on a document's shape: its keys and their kinds, how
        many items each list holds and what one looks like, how long its
        texts are, and a text's headings. What a reader needs to ask for a
        path without seeing the content."""
        return reader.outline(self.document(filename))

    def read(
        self,
        filename: str,
        paths: list | str | None = None,
        *,
        depth: int | None = None,
        max_items: int = reader.DEFAULT_MAX_ITEMS,
        max_text: int | None = None,
        limit: int = reader.DEFAULT_LIMIT,
        count_tokens: reader.TokenCounter | None = None,
    ) -> reader.ReadResult:
        """The values at ``paths`` in a file's document, exactly, within
        ``limit`` tokens; the outline when no path is given. See
        ``bicardinal.reader`` for how a path is written."""
        return reader.read(
            self.document(filename), paths, depth=depth, max_items=max_items,
            max_text=max_text, limit=limit, count_tokens=count_tokens,
        )

    def grep(
        self,
        pattern: str,
        filenames: list[str] | None = None,
        *,
        within: list | str | None = None,
        ignore_case: bool = False,
        max_matches: int = 20,
        skip: int = 0,
        context: int = 60,
        limit: int = reader.DEFAULT_LIMIT,
        count_tokens: reader.TokenCounter | None = None,
        timeout: float = 5.0,
    ) -> reader.ReadResult:
        """The lines where an RE2 regular expression matches, in the given
        files, or in every readable file. With one file named the matches are
        labelled by path alone; with more, by file and path."""
        options = dict(
            within=within, ignore_case=ignore_case, max_matches=max_matches,
            skip=skip, context=context, limit=limit, count_tokens=count_tokens,
            timeout=timeout,
        )
        if isinstance(filenames, str):
            filenames = [filenames]
        known = self._catalog.get_files()
        if filenames is None:
            names = known
        else:
            names = list(dict.fromkeys(filenames))
            present = set(known)
            missing = [f for f in names if f not in present]
            if missing:
                raise DocumentNotFound(", ".join(missing))
        documents = {}
        for f in names:
            stored = self._documents.get(f)
            if stored is None:
                if filenames is not None:
                    raise DocumentNotReadable(f)
                continue  # every readable file: one without a document is passed by
            documents[f] = stored.document
        if filenames is not None and len(names) == 1:
            return reader.grep(documents[names[0]], pattern, **options)
        return reader.grep_many(documents, pattern, **options)

    def query(
        self,
        filename: str,
        expression: str,
        *,
        timeout: float = 2.0,
        memory_mb: int = 256,
        max_items: int = reader.DEFAULT_MAX_ITEMS,
        max_text: int | None = None,
        limit: int = reader.DEFAULT_LIMIT,
        count_tokens: reader.TokenCounter | None = None,
    ) -> reader.ReadResult:
        """A jq expression over a file's document, in a child process held to
        ``timeout`` seconds and ``memory_mb``, its outputs within ``limit``
        tokens."""
        return reader.query(
            self.document(filename), expression, timeout=timeout, memory_mb=memory_mb,
            max_items=max_items, max_text=max_text, limit=limit, count_tokens=count_tokens,
        )

    def close(self) -> None:
        self._index.close()
        self._files.close()
        self._payload.close()
        self._documents.close()
        self._entries.close()
        if self._keywords is not None:
            self._keywords.close()
        self._catalog.close()

    def destroy(self) -> None:
        self._index.destroy()
        self._files.destroy()
        self._payload.destroy()
        self._documents.destroy()
        self._entries.destroy()
        if self._keywords is not None:
            self._keywords.destroy()
        self._catalog.destroy()
        (self._path / "embedding.json").unlink(missing_ok=True)

    def __enter__(self) -> "Collection":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
