from app.documents.chunking import StructuredWordChunker
from app.documents.models import SourceDocument
from app.documents.structured import MarkdownExtractor
from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.fingerprints import build_knowledge_document
from app.knowledge.models import DocumentMetadata
from app.knowledge.postgres import PostgresKnowledgeStore
from scripts.inspect_knowledge_catalog import SOURCE_DIR, prepare_document, print_write


def main() -> None:
    provider = LocalEmbeddingProvider()
    chunker = StructuredWordChunker()
    documents = (
        (
            SourceDocument(
                document_id="returns-faq",
                title="Вопросы о возврате товара",
                path=SOURCE_DIR / "returns-faq.md",
            ),
            DocumentMetadata(source_type="faq"),
        ),
        (
            SourceDocument(
                document_id="account-faq",
                title="Вопросы о личном кабинете",
                path=SOURCE_DIR / "account-faq.md",
            ),
            DocumentMetadata(source_type="faq"),
        ),
    )
    prepared = tuple(
        build_knowledge_document(
            prepare_document(source, MarkdownExtractor(), provider=provider, chunker=chunker),
            metadata,
        )
        for source, metadata in documents
    )

    results = PostgresKnowledgeStore().upsert_many(prepared)
    for document, result in zip(prepared, results, strict=True):
        print_write(document.document_id, result)


if __name__ == "__main__":
    main()