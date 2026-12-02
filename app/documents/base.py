from typing import Protocol

from app.documents.models import (
    DocumentChunk,
    ExtractedDocument,
    SourceDocument,
)


class DocumentExtractor(Protocol):
    def extract(self, source: SourceDocument) -> ExtractedDocument: ...


class TextChunker(Protocol):
    def split(self, document: ExtractedDocument) -> list[DocumentChunk]: ...