from dataclasses import dataclass
from enum import StrEnum
from app.documents.models import EmbeddedChunk, PreparedDocument


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    source_type: str
    allowed_groups: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.source_type.strip():
            raise ValueError("source_type не должен быть пустым")
        if any(not group.strip() for group in self.allowed_groups):
            raise ValueError("allowed_groups не должен содержать пустые группы")


@dataclass(frozen=True, slots=True)
class AccessContext:
    groups: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if any(not group.strip() for group in self.groups):
            raise ValueError("groups не должен содержать пустые группы")


@dataclass(frozen=True, slots=True)
class KnowledgeDocument:
    prepared: PreparedDocument
    metadata: DocumentMetadata
    content_hash: str
    processing_fingerprint: str

    @property
    def document_id(self) -> str:
        return self.prepared.source.document_id

    @property
    def chunks(self) -> tuple[EmbeddedChunk, ...]:
        return self.prepared.chunks


class CatalogWriteStatus(StrEnum):
    CREATED = "created"
    UNCHANGED = "unchanged"
    REPLACED = "replaced"


@dataclass(frozen=True, slots=True)
class CatalogWriteResult:
    status: CatalogWriteStatus
    document_id: str
    chunk_count: int
    processing_fingerprint: str