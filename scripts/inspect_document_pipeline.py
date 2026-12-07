from pathlib import Path

from app.documents.base import DocumentExtractor
from app.documents.chunking import StructuredWordChunker
from app.documents.models import PreparedDocument, SourceDocument
from app.documents.pipeline import DocumentPipeline
from app.documents.structured import DocxExtractor, MarkdownExtractor
from app.embeddings.local import LocalEmbeddingProvider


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


def print_document(
    prepared: PreparedDocument,
    *,
    provider: LocalEmbeddingProvider,
) -> None:
    print(f"Документ: {prepared.source.title}")
    print(f"Файл: {prepared.source.path}")
    print(f"Фрагментов: {len(prepared.chunks)}")
    print(f"Векторное пространство: {provider.config.vector_space_id}")
    print(f"Размерность: {provider.config.dimension}")

    for embedded_chunk in prepared.chunks:
        chunk = embedded_chunk.chunk
        print()
        print(f"{chunk.position + 1}. {chunk.chunk_id}")
        print(f"   {chunk.text}")
        print(f"   Чисел в векторе: {len(embedded_chunk.vector)}")


def main() -> None:
    sources: tuple[tuple[SourceDocument, DocumentExtractor], ...] = (
        (
            SourceDocument(
                document_id="support-policy",
                title="Регламент службы поддержки",
                path=SOURCE_DIR / "support-policy.md",
            ),
            MarkdownExtractor(),
        ),
        (
            SourceDocument(
                document_id="delivery-faq",
                title="Вопросы о доставке",
                path=SOURCE_DIR / "delivery-faq.docx",
            ),
            DocxExtractor(),
        ),
    )
    provider = LocalEmbeddingProvider()
    chunker = StructuredWordChunker()

    for index, (source, extractor) in enumerate(sources):
        if index:
            print("\n" + "=" * 72 + "\n")
        prepared = prepare_document(
            source,
            extractor,
            provider=provider,
            chunker=chunker,
        )
        print_document(prepared, provider=provider)


if __name__ == "__main__":
    main()