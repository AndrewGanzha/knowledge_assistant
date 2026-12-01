from dataclasses import dataclass

import numpy as np

from app.embeddings.local import LocalEmbeddingProvider


@dataclass(frozen=True, slots=True)
class SearchDocument:
    document_id: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class SearchResult:
    document: SearchDocument
    score: float


class InMemorySearch:
    def __init__(
        self,
        provider: LocalEmbeddingProvider,
        documents: list[SearchDocument],
    ) -> None:
        if not documents:
            raise ValueError("Для поиска нужен хотя бы один документ")

        document_ids = [document.document_id for document in documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Идентификаторы документов не должны повторяться")

        vectors = provider.embed_documents(
            [document.text for document in documents]
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(documents):
            raise ValueError("Модель вернула неожиданную форму векторов")

        self._provider = provider
        self._documents = tuple(documents)
        self._matrix = matrix

    @property
    def document_count(self) -> int:
        return len(self._documents)

    def search(
        self,
        query: str,
        *,
        limit: int = 3,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Поисковый запрос не должен быть пустым")
        if limit <= 0:
            raise ValueError("Количество результатов должно быть больше нуля")

        query_vector = np.asarray(
            self._provider.embed_query(query),
            dtype=np.float32,
        )
        if query_vector.ndim != 1 or query_vector.shape[0] != self._matrix.shape[1]:
            raise ValueError("Размерность запроса не совпадает с документами")

        scores = self._matrix @ query_vector
        ranked_indices = np.argsort(-scores, kind="stable")

        results: list[SearchResult] = []
        for index in ranked_indices:
            score = float(scores[index])
            if min_score is not None and score < min_score:
                continue
            results.append(
                SearchResult(
                    document=self._documents[index],
                    score=score,
                )
            )
            if len(results) == limit:
                break
        return results