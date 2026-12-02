import re

from app.documents.models import (
    DocumentChunk,
    ExtractedDocument,
    SourceDocument,
)


class PlainTextExtractor:
    def extract(self, source: SourceDocument) -> ExtractedDocument:
        if not source.path.exists():
            raise FileNotFoundError(f"Файл не найден: {source.path}")
        if not source.path.is_file():
            raise ValueError(f"Ожидался файл: {source.path}")
        if source.path.suffix.lower() != ".txt":
            raise ValueError("PlainTextExtractor поддерживает только файлы .txt")

        try:
            text = source.path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError as error:
            raise ValueError("TXT-файл должен быть сохранён в UTF-8") from error

        if not text:
            raise ValueError("TXT-файл не должен быть пустым")

        return ExtractedDocument(
            document_id=source.document_id,
            title=source.title,
            source_path=source.path,
            text=text,
        )


class ParagraphChunker:
    def split(self, document: ExtractedDocument) -> list[DocumentChunk]:
        paragraphs = [
            " ".join(part.split())
            for part in re.split(r"\n\s*\n", document.text)
            if part.strip()
        ]

        return [
            DocumentChunk(
                chunk_id=f"{document.document_id}:chunk-{position + 1:04d}",
                document_id=document.document_id,
                position=position,
                text=paragraph,
            )
            for position, paragraph in enumerate(paragraphs)
        ]