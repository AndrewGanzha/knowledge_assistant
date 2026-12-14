from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.models import AccessContext
from app.search.postgres import PostgresVectorSearch


def main() -> None:
    search = PostgresVectorSearch(LocalEmbeddingProvider())
    checks = (
        (
            "Служба поддержки",
            AccessContext(groups=frozenset({"support"})),
            "Сколько времени занимает возврат денег?",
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

    for name, context, query in checks:
        print(f"\n{name}")
        print(f"Запрос: {query}")
        for position, result in enumerate(search.search(query, context), start=1):
            print(
                f"{position}. {result.document_id} | "
                f"{result.section_heading or 'Без заголовка'} | "
                f"близость={result.score:.4f}"
            )


if __name__ == "__main__":
    main()