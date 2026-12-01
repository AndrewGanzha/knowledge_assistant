import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.embeddings.local import LocalEmbeddingProvider
from app.evaluation.search import QueryRanking, calculate_search_metrics
from app.search.memory import InMemorySearch, SearchDocument


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_PATH = PROJECT_ROOT / "data" / "documents.json"
EVALUATION_PATH = PROJECT_ROOT / "data" / "search-eval-v1.json"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "search-evaluation-v1.json"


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


def main() -> None:
    provider = LocalEmbeddingProvider()
    search = InMemorySearch(provider, load_documents())
    evaluation_items = load_json(EVALUATION_PATH)

    rankings: list[QueryRanking] = []
    observations: list[dict[str, object]] = []

    for item in evaluation_items:
        query_id = str(item["id"])
        query = str(item["query"])
        relevant_ids = frozenset(str(value) for value in item["relevant_ids"])
        results = search.search(query, limit=search.document_count)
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
                "query": query,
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

    metrics = {
        f"at_{k}": asdict(calculate_search_metrics(rankings, k=k))
        for k in (1, 3)
    }
    report = {
        "experiment": {
            "created_at": datetime.now(UTC).isoformat(),
            "model_id": provider.model_id,
            "model_revision": provider.model_revision,
            "documents": DOCUMENTS_PATH.name,
            "evaluation_dataset": EVALUATION_PATH.name,
        },
        "metrics": metrics,
        "observations": observations,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Запросов:", len(rankings))
    for k in (1, 3):
        result = metrics[f"at_{k}"]
        print(f"\nK = {k}")
        print(f"Hit Rate@{k}: {result['hit_rate']:.4f}")
        print(f"Recall@{k}: {result['recall_at_k']:.4f}")
        print(f"MRR@{k}: {result['mrr_at_k']:.4f}")
    print("\nОтчёт:", REPORT_PATH)


if __name__ == "__main__":
    main()