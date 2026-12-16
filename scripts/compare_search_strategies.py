import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.embeddings.local import LocalEmbeddingProvider
from app.evaluation.search import QueryRanking, calculate_search_metrics
from app.knowledge.models import AccessContext
from app.search.full_text import PostgresFullTextSearch
from app.search.hybrid import HybridSearch
from app.search.postgres import PostgresVectorSearch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_PATH = PROJECT_ROOT / "data" / "hybrid-search-eval-v1.json"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "hybrid-search-comparison-v1.json"


def load_items() -> list[dict[str, Any]]:
    return json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))


def main() -> None:
    provider = LocalEmbeddingProvider()
    vector_search = PostgresVectorSearch(provider)
    full_text_search = PostgresFullTextSearch()
    searches = {
        "vector": vector_search,
        "full_text": full_text_search,
        "hybrid": HybridSearch(vector_search, full_text_search),
    }
    context = AccessContext(groups=frozenset({"support"}))
    rankings: dict[str, list[QueryRanking]] = {name: [] for name in searches}
    observations: list[dict[str, object]] = []

    for item in load_items():
        query_id = str(item["id"])
        query = str(item["query"])
        relevant_ids = frozenset(str(value) for value in item["relevant_ids"])
        result_ids: dict[str, tuple[str, ...]] = {}

        for name, search in searches.items():
            results = search.search(query, context, limit=3)
            returned_ids = tuple(result.chunk_id for result in results)
            result_ids[name] = returned_ids
            rankings[name].append(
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
                "results": result_ids,
            }
        )

    metrics = {
        name: {
            f"at_{k}": asdict(calculate_search_metrics(strategy_rankings, k=k))
            for k in (1, 3)
        }
        for name, strategy_rankings in rankings.items()
    }
    report = {
        "experiment": {
            "created_at": datetime.now(UTC).isoformat(),
            "model_id": provider.model_id,
            "model_revision": provider.model_revision,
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

    for name, strategy_metrics in metrics.items():
        print(f"\nСтратегия: {name}")
        for k in (1, 3):
            result = strategy_metrics[f"at_{k}"]
            print(
                f"K={k}: Hit Rate={result['hit_rate']:.4f}, "
                f"Recall={result['recall_at_k']:.4f}, "
                f"MRR={result['mrr_at_k']:.4f}"
            )
    print("\nОтчёт:", REPORT_PATH)


if __name__ == "__main__":
    main()