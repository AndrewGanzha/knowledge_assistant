import sys

from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.models import AccessContext
from app.rag.context import ContextBuilder
from app.rag.generator import ProxyAPIGenerator
from app.rag.service import RAGService
from app.search.full_text import PostgresFullTextSearch
from app.search.hybrid import HybridSearch
from app.search.postgres import PostgresVectorSearch


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "Сколько ждать возврата оплаты?"
    provider = LocalEmbeddingProvider()
    search = HybridSearch(PostgresVectorSearch(provider), PostgresFullTextSearch())
    service = RAGService(ContextBuilder(search), ProxyAPIGenerator.from_env())
    result = service.answer(query, AccessContext(groups=frozenset({"support"})))

    print("Статус:", result.status.value)
    print("Ответ:", result.answer)
    print("Модель:", result.model or "не вызывалась")
    print("Токены:", result.input_tokens, "входных;", result.output_tokens, "выходных")
    for source in result.sources:
        print(f"{source.label}: {source.document_title} — {source.section_heading} ({source.chunk_id})")


if __name__ == "__main__":
    main()