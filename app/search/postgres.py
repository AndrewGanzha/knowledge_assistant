from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import or_, select, text
from sqlalchemy.dialects.postgresql import array
from sqlalchemy.orm import Session, sessionmaker

from app.database.connection import SessionFactory
from app.database.models import (
    DocumentVersionRow,
    KnowledgeChunkRow,
    KnowledgeDocumentRow,
)
from app.embeddings.base import EmbeddingProvider
from app.knowledge.models import AccessContext


class VectorSearchMode(StrEnum):
    AUTO = "auto"
    EXACT = "exact"
    HNSW = "hnsw"

@dataclass(frozen=True, slots=True)
class ChunkSearchResult:
    chunk_id: str
    document_id: str
    document_title: str
    section_heading: str | None
    text: str
    score: float


class PostgresVectorSearch:
    def __init__(
        self,
        provider: EmbeddingProvider,
        session_factory: sessionmaker[Session] = SessionFactory,
    ) -> None:
        self._provider = provider
        self._session_factory = session_factory

    def search(
        self,
        query: str,
        context: AccessContext,
        mode: VectorSearchMode = VectorSearchMode.AUTO,
        *,
        limit: int = 3,
    ) -> tuple[ChunkSearchResult, ...]:
        if not query.strip():
            raise ValueError("Поисковый запрос не должен быть пустым")
        if limit <= 0:
            raise ValueError("Количество результатов должно быть больше нуля")

        query_vector = self._provider.embed_query(query)
        distance = KnowledgeChunkRow.embedding.cosine_distance(query_vector)
        score = (1 - distance).label("score")

        allowed_groups = KnowledgeDocumentRow.metadata_json["allowed_groups"]
        access_condition = allowed_groups == []
        if context.groups:
            access_condition = or_(
                access_condition,
                allowed_groups.has_any(array(sorted(context.groups))),
            )

        statement = (
            select(
                KnowledgeChunkRow.chunk_id,
                DocumentVersionRow.document_id,
                KnowledgeDocumentRow.title.label("document_title"),
                KnowledgeChunkRow.section_heading,
                KnowledgeChunkRow.text,
                score,
            )
            .join(DocumentVersionRow, KnowledgeChunkRow.version_id == DocumentVersionRow.id)
            .join(KnowledgeDocumentRow, DocumentVersionRow.document_id == KnowledgeDocumentRow.document_id)
            .where(
                DocumentVersionRow.is_current.is_(True),
                DocumentVersionRow.vector_space_id == self._provider.config.vector_space_id,
                access_condition,
            )
            .order_by(distance)
            .limit(limit)
        )

        with self._session_factory.begin() as session:
            if mode is VectorSearchMode.EXACT:
                session.execute(text("SET LOCAL enable_indexscan = off"))
            elif mode is VectorSearchMode.HNSW:
                session.execute(text("SET LOCAL enable_seqscan = off"))
            rows = session.execute(statement).all()

        return tuple(
            ChunkSearchResult(
                chunk_id=row.chunk_id,
                document_id=row.document_id,
                document_title=row.document_title,
                section_heading=row.section_heading,
                text=row.text,
                score=float(row.score),
            )
            for row in rows
        )