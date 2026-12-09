from dataclasses import replace
from pathlib import Path

from app.documents.base import DocumentExtractor
from app.documents.chunking import StructuredWordChunker
from app.documents.models import PreparedDocument, SourceDocument
from app.documents.pipeline import DocumentPipeline
from app.documents.structured import DocxExtractor, MarkdownExtractor
from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.catalog import InMemoryKnowledgeCatalog
from app.knowledge.fingerprints import build_knowledge_document
from app.knowledge.models import (
    AccessContext,
    CatalogWriteResult,
    DocumentMetadata,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "data" / "source_documents"


def prepare_document(
    source: SourceDocument,
    extractor: DocumentExtractor,
    *,
    provider: LocalEmbeddingProvider,
    chunker: StructuredWordChunker,
) -> PreparedDocument:
    pipeline = DocumentPipeline(
        extractor=extractor,
        chunker=chunker,
        embedding_provider=provider,
    )
    return pipeline.prepare(source)


def print_write(label: str, result: CatalogWriteResult) -> None:
    print(
        f"{label}: {result.status.value}, "
        f"фрагментов={result.chunk_count}, "
        f"fingerprint={result.processing_fingerprint[:12]}"
    )


def format_chunk_count(count: int) -> str:
    if 11 <= count % 100 <= 14:
        word = "фрагментов"
    elif count % 10 == 1:
        word = "фрагмент"
    elif 2 <= count % 10 <= 4:
        word = "фрагмента"
    else:
        word = "фрагментов"
    return f"{count} {word}"


def main() -> None:
    provider = LocalEmbeddingProvider()
    chunker = StructuredWordChunker()

    policy_prepared = prepare_document(
        SourceDocument(
            document_id="support-policy",
            title="Регламент службы поддержки",
            path=SOURCE_DIR / "support-policy.md",
        ),
        MarkdownExtractor(),
        provider=provider,
        chunker=chunker,
    )
    faq_prepared = prepare_document(
        SourceDocument(
            document_id="delivery-faq",
            title="Вопросы о доставке",
            path=SOURCE_DIR / "delivery-faq.docx",
        ),
        DocxExtractor(),
        provider=provider,
        chunker=chunker,
    )

    policy_document = build_knowledge_document(
        policy_prepared,
        DocumentMetadata(
            source_type="policy",
            allowed_groups=frozenset({"support"}),
        ),
    )
    faq_document = build_knowledge_document(
        faq_prepared,
        DocumentMetadata(
            source_type="faq",
        ),
    )

    catalog = InMemoryKnowledgeCatalog()
    print("Запись в каталог:")
    print_write("support-policy", catalog.upsert(policy_document))
    print_write("delivery-faq", catalog.upsert(faq_document))
    print_write("повтор support-policy", catalog.upsert(policy_document))

    policy_for_two_groups = replace(
        policy_document,
        metadata=DocumentMetadata(
            source_type="policy",
            allowed_groups=frozenset({"support", "legal"}),
        ),
    )
    print_write(
        "новые группы support-policy",
        catalog.upsert(policy_for_two_groups),
    )

    print()
    print(f"Документов в каталоге: {catalog.document_count}")
    print(f"Фрагментов в каталоге: {catalog.chunk_count}")

    contexts = (
        (
            "Служба поддержки",
            AccessContext(groups=frozenset({"support"})),
        ),
        (
            "Отдел продаж",
            AccessContext(groups=frozenset({"sales"})),
        ),
        (
            "Юридический отдел",
            AccessContext(groups=frozenset({"legal"})),
        ),
    )

    print()
    print("Доступные документы:")
    for context_name, context in contexts:
        documents = catalog.visible_documents(context)
        document_ids = ", ".join(
            document.document_id for document in documents
        )
        chunk_count = len(catalog.visible_chunks(context))
        print(f"{context_name}: {document_ids} ({format_chunk_count(chunk_count)})")


if __name__ == "__main__":
    main()