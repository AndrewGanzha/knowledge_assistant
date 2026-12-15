from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.models import AccessContext
from app.search.full_text import PostgresFullTextSearch
from app.search.hybrid import HybridSearch
from app.search.postgres import PostgresVectorSearch


def main() -> None:
    provider = LocalEmbeddingProvider()
    search = HybridSearch(
        PostgresVectorSearch(provider),
        PostgresFullTextSearch(),
    )
    context = AccessContext(groups=frozenset({"support"}))
    queries = (
        "Сколько ждать возврата оплаты?",
        "идентификатор платежа",
        "Как изменить адрес доставки?",
    )

    for query in queries:
        print(f"\nЗапрос: {query}")
        for position, result in enumerate(search.search(query, context), start=1):
            vector_rank = result.vector_rank or "—"
            full_text_rank = result.full_text_rank or "—"
            print(
                f"{position}. {result.document_id} | "
                f"{result.section_heading or 'Без заголовка'} | "
                f"vector={vector_rank} | text={full_text_rank} | "
                f"RRF={result.score:.6f}"
            )


if __name__ == "__main__":
    main()