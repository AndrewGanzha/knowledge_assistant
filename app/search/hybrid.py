from dataclasses import dataclass
from math import inf

from app.knowledge.models import AccessContext
from app.search.full_text import PostgresFullTextSearch
from app.search.models import ChunkSearchResult
from app.search.postgres import PostgresVectorSearch


@dataclass(frozen=True, slots=True)
class HybridSearchResult:
    chunk_id: str
    document_id: str
    document_title: str
    section_heading: str | None
    text: str
    score: float
    vector_rank: int | None
    full_text_rank: int | None


class HybridSearch:
    def __init__(
        self,
        vector_search: PostgresVectorSearch,
        full_text_search: PostgresFullTextSearch,
        *,
        candidate_limit: int = 10,
        rrf_k: int = 60,
    ) -> None:
        if candidate_limit <= 0:
            raise ValueError("Количество кандидатов должно быть больше нуля")
        if rrf_k < 0:
            raise ValueError("Параметр rrf_k не должен быть отрицательным")
        self._vector_search = vector_search
        self._full_text_search = full_text_search
        self._candidate_limit = candidate_limit
        self._rrf_k = rrf_k

    def search(
        self,
        query: str,
        context: AccessContext,
        *,
        limit: int = 3,
    ) -> tuple[HybridSearchResult, ...]:
        if not query.strip():
            raise ValueError("Поисковый запрос не должен быть пустым")
        if limit <= 0:
            raise ValueError("Количество результатов должно быть больше нуля")

        candidate_limit = max(limit, self._candidate_limit)
        vector_results = self._vector_search.search(query, context, limit=candidate_limit)
        full_text_results = self._full_text_search.search(query, context, limit=candidate_limit)

        candidates: dict[str, ChunkSearchResult] = {}
        scores: dict[str, float] = {}
        vector_ranks: dict[str, int] = {}
        full_text_ranks: dict[str, int] = {}

        for rank, result in enumerate(vector_results, start=1):
            candidates[result.chunk_id] = result
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + 1 / (self._rrf_k + rank)
            vector_ranks[result.chunk_id] = rank

        for rank, result in enumerate(full_text_results, start=1):
            candidates[result.chunk_id] = result
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + 1 / (self._rrf_k + rank)
            full_text_ranks[result.chunk_id] = rank

        ordered_ids = sorted(
            candidates,
            key=lambda chunk_id: (
                -scores[chunk_id],
                min(vector_ranks.get(chunk_id, inf), full_text_ranks.get(chunk_id, inf)),
                chunk_id,
            ),
        )

        return tuple(
            self._as_hybrid_result(
                candidates[chunk_id],
                score=scores[chunk_id],
                vector_rank=vector_ranks.get(chunk_id),
                full_text_rank=full_text_ranks.get(chunk_id),
            )
            for chunk_id in ordered_ids[:limit]
        )

    @staticmethod
    def _as_hybrid_result(
        result: ChunkSearchResult,
        *,
        score: float,
        vector_rank: int | None,
        full_text_rank: int | None,
    ) -> HybridSearchResult:
        return HybridSearchResult(
            chunk_id=result.chunk_id,
            document_id=result.document_id,
            document_title=result.document_title,
            section_heading=result.section_heading,
            text=result.text,
            score=score,
            vector_rank=vector_rank,
            full_text_rank=full_text_rank,
        )