import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from app.embeddings.local import LocalEmbeddingProvider
from app.embeddings.models import (
    E5_SMALL,
    RUBERT_TINY2,
    EmbeddingModelConfig,
)
from app.evaluation.search import QueryRanking, calculate_search_metrics
from app.search.memory import InMemorySearch, SearchDocument


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_PATH = PROJECT_ROOT / "data" / "documents.json"
EVALUATION_PATH = PROJECT_ROOT / "data" / "search-eval-v1.json"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "embedding-model-comparison-v1.json"
MODEL_CONFIGS = (E5_SMALL, RUBERT_TINY2)


def load_json(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_documents() -> list[SearchDocument]:
    return [
        SearchDocument(
            document_id=str(record["id"]),
            title=str(record["title"]),
            text=str(record["text"]),
        )
        for record in load_json(DOCUMENTS_PATH)
    ]


def evaluate_model(
    config: EmbeddingModelConfig,
    documents: list[SearchDocument],
    evaluation_items: list[dict[str, Any]],
) -> dict[str, object]:
    load_started = perf_counter()
    provider = LocalEmbeddingProvider(config)
    load_seconds = perf_counter() - load_started

    index_started = perf_counter()
    search = InMemorySearch(provider, documents)
    index_seconds = perf_counter() - index_started

    rankings: list[QueryRanking] = []
    observations: list[dict[str, object]] = []
    query_seconds: list[float] = []

    for item in evaluation_items:
        query_id = str(item["id"])
        query = str(item["query"])
        relevant_ids = frozenset(str(value) for value in item["relevant_ids"])

        query_started = perf_counter()
        results = search.search(query, limit=search.document_count)
        query_seconds.append(perf_counter() - query_started)

        returned_ids = tuple(
            result.document.document_id for result in results
        )
        rankings.append(
            QueryRanking(
                query_id=query_id,
                relevant_ids=relevant_ids,
                returned_ids=returned_ids,
            )
        )
        observations.append(
            {
                "id": query_id,
                "relevant_ids": sorted(relevant_ids),
                "ranking": [
                    {
                        "document_id": result.document.document_id,
                        "score": round(result.score, 6),
                    }
                    for result in results
                ],
            }
        )

    return {
        "model": asdict(config),
        "timing": {
            "load_seconds": round(load_seconds, 6),
            "index_seconds": round(index_seconds, 6),
            "average_query_ms": round(
                sum(query_seconds) / len(query_seconds) * 1000,
                3,
            ),
        },
        "metrics": {
            f"at_{k}": asdict(calculate_search_metrics(rankings, k=k))
            for k in (1, 3)
        },
        "observations": observations,
    }


def main() -> None:
    documents = load_documents()
    evaluation_items = load_json(EVALUATION_PATH)
    results = [
        evaluate_model(config, documents, evaluation_items)
        for config in MODEL_CONFIGS
    ]

    report = {
        "comparison": {
            "created_at": datetime.now(UTC).isoformat(),
            "device": "cpu",
            "documents": DOCUMENTS_PATH.name,
            "evaluation_dataset": EVALUATION_PATH.name,
            "document_count": len(documents),
            "query_count": len(evaluation_items),
        },
        "results": results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for result in results:
        model = result["model"]
        timing = result["timing"]
        metrics = result["metrics"]
        print(f"\nМодель: {model['model_id']}")
        print(f"Пространство: {model['vector_space_id']}")
        print(f"Размерность: {model['dimension']}")
        print(f"Индексация: {timing['index_seconds']:.4f} с")
        print(f"Средний поиск: {timing['average_query_ms']:.2f} мс")
        print(f"Hit Rate@1: {metrics['at_1']['hit_rate']:.4f}")
        print(f"Recall@3: {metrics['at_3']['recall_at_k']:.4f}")
        print(f"MRR@3: {metrics['at_3']['mrr_at_k']:.4f}")

    print("\nОтчёт:", REPORT_PATH)


if __name__ == "__main__":
    main()