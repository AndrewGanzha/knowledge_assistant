import json
from pathlib import Path

from app.documents.chunking import StructuredWordChunker
from app.documents.models import SourceDocument
from app.documents.structured import MarkdownExtractor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "source_documents" / "support-policy.md"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "chunking-inspection-v1.json"


def main() -> None:
    source = SourceDocument(
        document_id="support-policy",
        title="Регламент службы поддержки",
        path=SOURCE_PATH,
    )
    document = MarkdownExtractor().extract(source)
    chunker = StructuredWordChunker()
    chunks = chunker.split(document)

    report = {
        "source": str(source.path.relative_to(PROJECT_ROOT)),
        "document_id": source.document_id,
        "section_count": len(document.sections),
        "chunking": {
            "max_words": chunker.config.max_words,
            "overlap_words": chunker.config.overlap_words,
            "strategy_version": chunker.config.strategy_version,
        },
        "chunk_count": len(chunks),
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "position": chunk.position,
                "section_heading": chunk.section_heading,
                "word_count": len(chunk.text.split()),
                "text": chunk.text,
            }
            for chunk in chunks
        ],
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Разделов: {report['section_count']}")
    print(f"Фрагментов: {report['chunk_count']}")
    print(
        "Настройки: "
        f"max_words={chunker.config.max_words}, "
        f"overlap_words={chunker.config.overlap_words}"
    )
    for chunk in report["chunks"]:
        print()
        print(
            f"{chunk['position'] + 1}. {chunk['section_heading']} "
            f"({chunk['word_count']} слов)"
        )
        print(chunk["text"])
    print()
    print(f"Отчёт: {REPORT_PATH}")


if __name__ == "__main__":
    main()