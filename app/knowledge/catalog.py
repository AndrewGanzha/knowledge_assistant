from app.documents.models import EmbeddedChunk
from app.knowledge.access import DocumentAccessPolicy
from app.knowledge.models import (
    AccessContext,
    CatalogWriteResult,
    CatalogWriteStatus,
    KnowledgeDocument,
)


class InMemoryKnowledgeCatalog:
    def __init__(
        self,
        access_policy: DocumentAccessPolicy | None = None,
    ) -> None:
        self._access_policy = access_policy or DocumentAccessPolicy()
        self._documents: dict[str, KnowledgeDocument] = {}

    def upsert(self, document: KnowledgeDocument) -> CatalogWriteResult:
        key = document.document_id
        current = self._documents.get(key)

        if current is None:
            status = CatalogWriteStatus.CREATED
            self._documents[key] = document
        elif (
            current.processing_fingerprint == document.processing_fingerprint
            and current.metadata == document.metadata
        ):
            status = CatalogWriteStatus.UNCHANGED
        else:
            status = CatalogWriteStatus.REPLACED
            self._documents[key] = document

        return CatalogWriteResult(
            status=status,
            document_id=document.document_id,
            chunk_count=len(document.chunks),
            processing_fingerprint=document.processing_fingerprint,
        )

    def visible_documents(
        self,
        context: AccessContext,
    ) -> tuple[KnowledgeDocument, ...]:
        return tuple(
            document
            for key, document in sorted(self._documents.items())
            if self._access_policy.can_read(document.metadata, context)
        )

    def visible_chunks(
        self,
        context: AccessContext,
    ) -> tuple[EmbeddedChunk, ...]:
        return tuple(
            chunk
            for document in self.visible_documents(context)
            for chunk in document.chunks
        )

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return sum(len(document.chunks) for document in self._documents.values())