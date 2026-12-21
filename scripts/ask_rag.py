import sys

from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.models import AccessContext
from app.rag.context import ContextBuilder
from app.rag.generator import ProxyAPIGenerator
from app.rag.service import RAGService
from app.search.full_text import PostgresFullTextSearch
from app.search.hybrid import HybridSearch
from app.search.postgres import PostgresVectorSearch
from app.rag.rewriter import ProxyAPIQueryRewriter


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "Сколько ждать возврата оплаты?"
    provider = LocalEmbeddingProvider()
    search = HybridSearch(PostgresVectorSearch(provider), PostgresFullTextSearch())
    service = RAGService(
        ContextBuilder(search),
        ProxyAPIQueryRewriter.from_env(),
        ProxyAPIGenerator.from_env(),
    )
    result = service.answer(query, AccessContext(groups=frozenset({"support"})))

    print("Статус:", result.status.value)
    print("Статус:", result.status.value)
    print("Поисковый запрос:", result.search_query)
    print("Ответ:", result.answer)
    print("Модель переписывания:", result.rewrite_model or "не вызывалась")
    print(
        "Токены переписывания:", result.rewrite_input_tokens, "входных;",
        result.rewrite_output_tokens, "выходных",
    )
    print("Модель ответа:", result.model or "не вызывалась")
    print("Токены ответа:", result.input_tokens, "входных;", result.output_tokens, "выходных")
    print("Ответ:", result.answer)
    print("Модель:", result.model or "не вызывалась")
    print("Токены:", result.input_tokens, "входных;", result.output_tokens, "выходных")
    for source in result.sources:
        print(f"{source.label}: {source.document_title} — {source.section_heading} ({source.chunk_id})")


if __name__ == "__main__":
    main()