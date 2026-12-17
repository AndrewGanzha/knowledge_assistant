from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.models import AccessContext
from app.rag.context import ContextBuilder
from app.search.full_text import PostgresFullTextSearch
from app.search.hybrid import HybridSearch
from app.search.postgres import PostgresVectorSearch


def main() -> None:
    provider = LocalEmbeddingProvider()
    hybrid_search = HybridSearch(
        PostgresVectorSearch(provider),
        PostgresFullTextSearch(),
    )
    builder = ContextBuilder(
    hybrid_search,
    max_sources=2,
    max_context_words=100,
)
    checks = (
        (
            "Служба поддержки",
            AccessContext(groups=frozenset({"support"})),
            "Сколько ждать возврата оплаты?",
        ),
        (
            "Отдел продаж",
            AccessContext(groups=frozenset({"sales"})),
            "Как изменить адрес доставки?",
        ),
        (
            "Юридический отдел",
            AccessContext(groups=frozenset({"legal"})),
            "Что делать, если товар сломался во время гарантии?",
        ),
    )

    for name, access_context, query in checks:
        prepared = builder.build(query, access_context)
        print(f"\n{name}")
        print(f"Вопрос: {prepared.query}")
        print(f"Кандидатов: {prepared.candidate_count}")
        print(f"Источников в контексте: {len(prepared.sources)}")
        print(f"Пропущено: {prepared.omitted_count}")
        print(f"Слов в контексте: {prepared.word_count}")
        print("\nПодготовленный контекст:")
        print(prepared.text or "Подходящих источников нет")


if __name__ == "__main__":
    main()