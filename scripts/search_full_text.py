from app.knowledge.models import AccessContext
from app.search.full_text import PostgresFullTextSearch


def main() -> None:
    search = PostgresFullTextSearch()
    checks = (
        (
            "Служба поддержки",
            AccessContext(groups=frozenset({"support"})),
            "идентификатор платежа",
        ),
        (
            "Отдел продаж",
            AccessContext(groups=frozenset({"sales"})),
            "номер отслеживания",
        ),
        (
            "Отдел продаж",
            AccessContext(groups=frozenset({"sales"})),
            "изменение адреса",
        ),
    )

    for name, context, query in checks:
        print(f"\n{name}")
        print(f"Запрос: {query}")
        results = search.search(query, context)
        if not results:
            print("Совпадений не найдено")
            continue
        for position, result in enumerate(results, start=1):
            print(
                f"{position}. {result.document_id} | "
                f"{result.section_heading or 'Без заголовка'} | "
                f"ранг={result.score:.4f}"
            )


if __name__ == "__main__":
    main()