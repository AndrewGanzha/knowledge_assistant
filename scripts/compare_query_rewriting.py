from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.models import AccessContext
from app.rag.rewriter import ProxyAPIQueryRewriter
from app.search.full_text import PostgresFullTextSearch
from app.search.hybrid import HybridSearch, HybridSearchResult
from app.search.postgres import PostgresVectorSearch


QUERIES = (
    "когда вернут денги после атмены заказа?",
    "как поменять мыло в лк?",
    "где трек после отправки?",
    "я вчера отменил заказ, потом закрыл приложение, а сегодня денег всё ещё нет — сколько их ждать?",
    "не отменяйте заказ AB-2048, мне нужно только поменять адрес доставки",
    "Можно ли вернуть товар надлежащего качества?",
)


def print_results(title: str, results: tuple[HybridSearchResult, ...]) -> None:
    print(title)
    for position, result in enumerate(results, start=1):
        print(f"{position}. {result.document_id} | {result.section_heading}")


def main() -> None:
    provider = LocalEmbeddingProvider()
    search = HybridSearch(PostgresVectorSearch(provider), PostgresFullTextSearch())
    rewriter = ProxyAPIQueryRewriter.from_env()
    context = AccessContext(groups=frozenset({"support"}))

    for query in QUERIES:
        rewritten = rewriter.rewrite(query)
        original_results = search.search(query, context, limit=3)
        rewritten_results = search.search(rewritten.search_query, context, limit=3)

        print("Исходный вопрос:", query)
        print("Поисковый запрос:", rewritten.search_query)
        print_results("Поиск без переписывания:", original_results)
        print_results("Поиск после переписывания:", rewritten_results)
        original_ids = tuple(result.chunk_id for result in original_results)
        rewritten_ids = tuple(result.chunk_id for result in rewritten_results)
        print("Порядок изменился:", "да" if original_ids != rewritten_ids else "нет")
        print()


if __name__ == "__main__":
    main()