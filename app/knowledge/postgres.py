from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.database.connection import SessionFactory
from app.database.models import (
    DocumentVersionRow,
    KnowledgeChunkRow,
    KnowledgeDocumentRow,
)
from app.knowledge.models import (
    CatalogWriteResult,
    CatalogWriteStatus,
    KnowledgeDocument,
)

class PostgresKnowledgeStore:
    def __init__(
        self,
        session_factory: sessionmaker[Session] = SessionFactory,
    ) -> None:
        self._session_factory = session_factory

    def upsert(self, document: KnowledgeDocument) -> CatalogWriteResult:
        return self.upsert_many((document,))[0]

    def upsert_many(
        self,
        documents: Sequence[KnowledgeDocument],
    ) -> tuple[CatalogWriteResult, ...]:
        with self._session_factory.begin() as session:
            return tuple(
                self._upsert_one(session, document)
                for document in documents
            )

    def _upsert_one(
        self,
        session: Session,
        document: KnowledgeDocument,
    ) -> CatalogWriteResult:
        metadata_json = {
            "source_type": document.metadata.source_type,
            "allowed_groups": sorted(document.metadata.allowed_groups),
        }
        source = document.prepared.source

        document_row = session.get(
            KnowledgeDocumentRow,
            document.document_id,
            with_for_update=True,
        )
        current_version = session.scalar(
            select(DocumentVersionRow)
            .where(
                DocumentVersionRow.document_id == document.document_id,
                DocumentVersionRow.is_current.is_(True),
            )
            .with_for_update()
        )

        if document_row is None:
            document_row = KnowledgeDocumentRow(
                document_id=document.document_id,
                title=source.title,
                source_path=str(source.path),
                metadata_json=metadata_json,
            )
            session.add(document_row)
            session.flush()
            self._activate_version(session, document, current_version=None)
            status = CatalogWriteStatus.CREATED
        elif current_version is None:
            raise RuntimeError(
                f"У документа {document.document_id} нет текущей версии"
            )
        elif (
            current_version.processing_fingerprint
            == document.processing_fingerprint
            and document_row.title == source.title
            and document_row.source_path == str(source.path)
            and document_row.metadata_json == metadata_json
        ):
            status = CatalogWriteStatus.UNCHANGED
        else:
            document_row.title = source.title
            document_row.source_path = str(source.path)
            document_row.metadata_json = metadata_json

            if (
                current_version.processing_fingerprint
                != document.processing_fingerprint
            ):
                self._activate_version(
                    session,
                    document,
                    current_version=current_version,
                )
            status = CatalogWriteStatus.REPLACED

        return CatalogWriteResult(
            status=status,
            document_id=document.document_id,
            chunk_count=len(document.chunks),
            processing_fingerprint=document.processing_fingerprint,
        )

    @staticmethod
    def _activate_version(
        session: Session,
        document: KnowledgeDocument,
        *,
        current_version: DocumentVersionRow | None,
    ) -> None:
        if current_version is not None:
            current_version.is_current = False
            session.flush()

        version = session.scalar(
            select(DocumentVersionRow).where(
                DocumentVersionRow.document_id == document.document_id,
                DocumentVersionRow.processing_fingerprint
                == document.processing_fingerprint,
            )
        )
        if version is None:
            version = DocumentVersionRow(
                document_id=document.document_id,
                content_hash=document.content_hash,
                processing_fingerprint=document.processing_fingerprint,
                vector_space_id=document.chunks[0].vector_space_id,
                is_current=True,
            )
            session.add(version)
            session.flush()

            chunk_rows = [
                KnowledgeChunkRow(
                    version_id=version.id,
                    chunk_id=embedded.chunk.chunk_id,
                    position=embedded.chunk.position,
                    section_heading=embedded.chunk.section_heading,
                    text=embedded.chunk.text,
                    strategy_version=embedded.chunk.strategy_version,
                    embedding=list(embedded.vector),
                )
                for embedded in document.chunks
            ]
            session.add_all(chunk_rows)
        else:
            version.is_current = True