from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.database.connection import SessionFactory
from app.database.models import DocumentVersionRow, KnowledgeChunkRow, KnowledgeDocumentRow
from app.knowledge.models import AccessContext
from app.search.access import build_access_condition
from app.search.models import ChunkSearchResult


class PostgresFullTextSearch:
    def __init__(
        self,
        session_factory: sessionmaker[Session] = SessionFactory,
    ) -> None:
        self._session_factory = session_factory

    def search(
        self,
        query: str,
        context: AccessContext,
        *,
        limit: int = 3,
    ) -> tuple[ChunkSearchResult, ...]:
        if not query.strip():
            raise ValueError("Поисковый запрос не должен быть пустым")
        if limit <= 0:
            raise ValueError("Количество результатов должно быть больше нуля")

        ts_query = func.websearch_to_tsquery("russian", query.strip())
        score = func.ts_rank_cd(KnowledgeChunkRow.search_vector, ts_query, 32).label("score")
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
                build_access_condition(context),
                KnowledgeChunkRow.search_vector.op("@@")(ts_query),
            )
            .order_by(score.desc(), KnowledgeChunkRow.chunk_id)
            .limit(limit)
        )

        with self._session_factory() as session:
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