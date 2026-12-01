import json
from pathlib import Path

from app.embeddings.local import LocalEmbeddingProvider
from app.search.memory import InMemorySearch, SearchDocument


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_PATH = PROJECT_ROOT / "data" / "documents.json"

QUERIES = [
    "Когда вернут деньги после отмены заказа?",
    "Я забыл пароль и не могу войти в личный кабинет",
    "Когда курьер привезёт мой заказ?",
    "Хочу вернуть покупку и получить оплату обратно",
]


def load_documents() -> list[SearchDocument]:
    content = DOCUMENTS_PATH.read_text(encoding="utf-8")
    records = json.loads(content)
    return [
        SearchDocument(
            document_id=record["id"],
            title=record["title"],
            text=record["text"],
        )
        for record in records
    ]


def main() -> None:
    documents = load_documents()
    provider = LocalEmbeddingProvider()
    search = InMemorySearch(provider, documents)

    print("Модель:", provider.model_id)
    print("Документов:", search.document_count)

    for query in QUERIES:
        print(f"\nЗапрос: {query}")
        results = search.search(query, limit=3)
        for position, result in enumerate(results, start=1):
            print(
                f"{position}. {result.document.title} "
                f"({result.document.document_id}), "
                f"близость={result.score:.4f}"
            )


if __name__ == "__main__":
    main()