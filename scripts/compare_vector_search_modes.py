import json
from pathlib import Path

from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.models import AccessContext
from app.search.postgres import PostgresVectorSearch, VectorSearchMode


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "artifacts" / "vector-search-mode-comparison-v1.json"


def main() -> None:
    search = PostgresVectorSearch(LocalEmbeddingProvider())
    context = AccessContext(groups=frozenset({"support"}))
    queries = (
        "Сколько времени занимает возврат денег?",
        "Как узнать дату доставки заказа?",
        "Можно ли вернуть товар надлежащего качества?",
        "Что делать, если товар сломался во время гарантии?",
    )

    observations: list[dict[str, object]] = []
    overlaps: list[float] = []

    for query in queries:
        exact = search.search(query, context, limit=5, mode=VectorSearchMode.EXACT)
        hnsw = search.search(query, context, limit=5, mode=VectorSearchMode.HNSW)
        exact_ids = tuple(result.chunk_id for result in exact)
        hnsw_ids = tuple(result.chunk_id for result in hnsw)
        overlap = len(set(exact_ids) & set(hnsw_ids)) / len(exact_ids)
        overlaps.append(overlap)
        observations.append(
            {
                "query": query,
                "exact_chunk_ids": exact_ids,
                "hnsw_chunk_ids": hnsw_ids,
                "overlap_at_5": overlap,
            }
        )

        print(f"\nЗапрос: {query}")
        print("Точный поиск:", ", ".join(exact_ids))
        print("HNSW:", ", ".join(hnsw_ids))
        print(f"Совпадение первых пяти: {overlap:.2%}")

    report = {
        "query_count": len(queries),
        "limit": 5,
        "average_overlap_at_5": sum(overlaps) / len(overlaps),
        "observations": observations,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nСреднее совпадение: {report['average_overlap_at_5']:.2%}")
    print("Отчёт:", REPORT_PATH)


if __name__ == "__main__":
    main()