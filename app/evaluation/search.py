from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QueryRanking:
    query_id: str
    relevant_ids: frozenset[str]
    returned_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.relevant_ids:
            raise ValueError("Для запроса нужен хотя бы один правильный документ")


@dataclass(frozen=True, slots=True)
class SearchMetrics:
    query_count: int
    hit_rate: float
    recall_at_k: float
    mrr_at_k: float


def calculate_search_metrics(
    rankings: list[QueryRanking],
    *,
    k: int,
) -> SearchMetrics:
    if not rankings:
        raise ValueError("Для оценки нужен хотя бы один запрос")
    if k <= 0:
        raise ValueError("Значение K должно быть больше нуля")

    hits = 0
    recall_sum = 0.0
    reciprocal_rank_sum = 0.0

    for ranking in rankings:
        returned_at_k = ranking.returned_ids[:k]
        found_ids = set(returned_at_k) & ranking.relevant_ids

        if found_ids:
            hits += 1
        recall_sum += len(found_ids) / len(ranking.relevant_ids)

        for position, document_id in enumerate(returned_at_k, start=1):
            if document_id in ranking.relevant_ids:
                reciprocal_rank_sum += 1 / position
                break

    query_count = len(rankings)
    return SearchMetrics(
        query_count=query_count,
        hit_rate=hits / query_count,
        recall_at_k=recall_sum / query_count,
        mrr_at_k=reciprocal_rank_sum / query_count,
    )