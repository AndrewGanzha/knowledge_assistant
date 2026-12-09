from pathlib import Path

from app.documents.chunking import StructuredWordChunker
from app.documents.models import SourceDocument
from app.documents.pipeline import DocumentPipeline
from app.documents.structured import MarkdownExtractor
from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.fingerprints import build_knowledge_document
from app.knowledge.models import DocumentMetadata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "source_documents" / "support-policy.md"


def main() -> None:
    pipeline = DocumentPipeline(
        extractor=MarkdownExtractor(),
        chunker=StructuredWordChunker(),
        embedding_provider=LocalEmbeddingProvider(),
    )
    prepared = pipeline.prepare(
        SourceDocument(
            document_id="support-policy",
            title="Регламент службы поддержки",
            path=SOURCE_PATH,
        )
    )
    metadata = DocumentMetadata(
        source_type="policy",
        allowed_groups=frozenset({"support"}),
    )

    first = build_knowledge_document(prepared, metadata)
    second = build_knowledge_document(prepared, metadata)

    print(f"Хеш исходного файла: {first.content_hash[:12]}")
    print(f"Отпечаток обработки: {first.processing_fingerprint[:12]}")
    print(f"Фрагментов: {len(first.chunks)}")
    print(f"Хеши совпадают: {first.content_hash == second.content_hash}")
    print(
        "Отпечатки совпадают: "
        f"{first.processing_fingerprint == second.processing_fingerprint}"
    )


if __name__ == "__main__":
    main()