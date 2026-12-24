from __future__ import annotations

import math
from pathlib import Path

import brinicle
import numpy as np


def _build_lexical_config() -> brinicle.LexicalConfig:
    cfg = brinicle.LexicalConfig()
    cfg.build_title_weight = 0.0
    cfg.search_title_weight = 0.0
    cfg.build_attr_weight = 0.0
    cfg.search_attr_weight = 0.0
    cfg.build_subcategory_weight = 0.0
    cfg.search_subcategory_weight = 0.0
    # The filename has no part in the distance. When it had, any chunk of the
    # same file was nearer than all others, the graph linked inside files, and
    # a search of the whole collection missed much of what is nearest.
    # Collections made that way keep it: these are saved with the index.
    cfg.build_category_weight = 0.0
    cfg.search_category_weight = 0.0
    cfg.build_vector_weight = 1.0
    cfg.search_vector_weight = 1.0
    cfg.vector_normalized = True
    return cfg


def _unit(vector: np.ndarray) -> np.ndarray:
    """``vector`` at length 1: the index is told that all of them are."""
    return vector / max(float(np.sqrt(vector @ vector)), 1e-12)


class Index:
    def __init__(
        self,
        path: str | Path,
        vector_dim: int,
        *,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        n_shards: int = 1,
        build_n_threads: int = 1,
    ) -> None:
        self._vector_dim = vector_dim
        self._engine = brinicle.ItemSearchEngine(
            str(path),
            dim=7,
            vector_dim=vector_dim,
            lexical_config=_build_lexical_config(),
            M=M,
            ef_construction=ef_construction,
            ef_search=ef_search,
            n_shards=n_shards,
            build_n_threads=build_n_threads,
            title_ratio=1.0,
        )

    def init(self, mode: str = "build") -> None:
        self._engine.init(mode)

    def ingest(self, chunk_id: str, vector: np.ndarray, filename: str) -> None:
        assert vector.shape == (self._vector_dim,), "vector dim mismatch"
        self._engine.ingest(chunk_id, "", category=filename, vector=_unit(vector))

    def finalize(self) -> None:
        self._engine.finalize()

    def optimize(self, *, force: bool = False) -> bool:
        """Merge what was added or deleted since the graph was built, by
        building it again: when there is enough of it, or always with
        ``force``. Whether it did."""
        if not (force or self._engine.needs_rebuild()):
            return False
        self._engine.rebuild_compact(M=0)  # 0: as the index was opened
        return True

    def search_with_distance(
        self,
        vector: np.ndarray,
        k: int = 10,
        *,
        threshold: float = math.inf,
        efs: int | None = None,
        n_jobs: int = 1,
    ) -> list[tuple[str, float]]:
        return self._engine.search_with_distance(
            "",
            k=k,
            efs=efs,
            threshold=threshold,
            vector=_unit(vector),
            n_jobs=n_jobs,
        )

    def search_among(
        self, vector: np.ndarray, chunk_ids: list[str], k: int = 10, *, threshold: float = math.inf
    ) -> list[tuple[str, float]]:
        """The ``k`` nearest of ``chunk_ids``, each compared with ``vector``."""
        return self._engine.search_among(
            "", chunk_ids, k=k, threshold=threshold, vector=_unit(vector)
        )

    def get_vectors(self, chunk_ids: list[str]) -> tuple[list[str], np.ndarray]:
        """The stored vectors (length 1) of the ids found, in the order given."""
        return self._engine.get_vectors(chunk_ids)

    @property
    def has_index(self) -> bool:
        return self._engine.has_index

    def delete(self, chunk_ids: list[str]) -> None:
        self._engine.delete_items(chunk_ids)

    def close(self) -> None:
        self._engine.close()

    def destroy(self) -> None:
        self._engine.destroy()
