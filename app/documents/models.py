from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SourceDocument:
    document_id: str
    title: str
    path: Path


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    document_id: str
    title: str
    source_path: Path
    text: str


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    position: int
    text: str


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    chunk: DocumentChunk
    vector: tuple[float, ...]
    vector_space_id: str


@dataclass(frozen=True, slots=True)
class PreparedDocument:
    source: SourceDocument
    chunks: tuple[EmbeddedChunk, ...]