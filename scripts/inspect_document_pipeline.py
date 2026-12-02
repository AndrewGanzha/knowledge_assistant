from pathlib import Path

from app.documents.models import SourceDocument
from app.documents.pipeline import DocumentPipeline
from app.documents.text import ParagraphChunker, PlainTextExtractor
from app.embeddings.local import LocalEmbeddingProvider


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    source = SourceDocument(
        document_id="support-guide",
        title="Правила службы поддержки",
        path=PROJECT_ROOT / "data" / "source_documents" / "support-guide.txt",
    )

    provider = LocalEmbeddingProvider()
    pipeline = DocumentPipeline(
        extractor=PlainTextExtractor(),
        chunker=ParagraphChunker(),
        embedding_provider=provider,
    )
    prepared = pipeline.prepare(source)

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


if __name__ == "__main__":
    main()