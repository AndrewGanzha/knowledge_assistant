from app.documents.chunking import StructuredWordChunker
from app.documents.models import SourceDocument
from app.documents.structured import DocxExtractor, MarkdownExtractor
from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.fingerprints import build_knowledge_document
from app.knowledge.models import DocumentMetadata
from app.knowledge.postgres import PostgresKnowledgeStore
from scripts.inspect_knowledge_catalog import (
    SOURCE_DIR,
    prepare_document,
    print_write,
)


def main() -> None:
    provider = LocalEmbeddingProvider()
    chunker = StructuredWordChunker()

    policy = build_knowledge_document(
        prepare_document(
            SourceDocument(
                document_id="support-policy",
                title="Регламент службы поддержки",
                path=SOURCE_DIR / "support-policy.md",
            ),
            MarkdownExtractor(),
            provider=provider,
            chunker=chunker,
        ),
        DocumentMetadata(
            source_type="policy",
            allowed_groups=frozenset({"support", "legal"}),
        ),
    )
    faq = build_knowledge_document(
        prepare_document(
            SourceDocument(
                document_id="delivery-faq",
                title="Вопросы о доставке",
                path=SOURCE_DIR / "delivery-faq.docx",
            ),
            DocxExtractor(),
            provider=provider,
            chunker=chunker,
        ),
        DocumentMetadata(source_type="faq"),
    )

    store = PostgresKnowledgeStore()
    policy_result, faq_result = store.upsert_many((policy, faq))
    repeated_policy = store.upsert(policy)

    print("Запись в PostgreSQL:")
    print_write("support-policy", policy_result)
    print_write("delivery-faq", faq_result)
    print_write("повтор support-policy", repeated_policy)


if __name__ == "__main__":
    main()