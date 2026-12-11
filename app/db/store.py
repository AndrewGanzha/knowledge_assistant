from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pgvector import Vector
from psycopg import Connection
from psycopg import errors as psycopg_errors

from app.db.connection import connect, ensure_schema
from app.db.settings import DatabaseSettings
from app.documents.models import (
    DocumentChunk,
    EmbeddedChunk,
    PreparedDocument,
    SourceDocument,
)
from app.knowledge.models import (
    AccessContext,
    CatalogWriteResult,
    CatalogWriteStatus,
    DocumentMetadata,
    KnowledgeDocument,
)

# Фильтр доступа в SQL повторяет DocumentAccessPolicy.can_read:
# документ без ограничений виден всем, иначе нужна хотя бы одна общая группа.
# При изменении политики обновите оба условия.
_DOCUMENT_ACCESS_FILTER = (
    "(cardinality(d.allowed_groups) = 0"
    " OR d.allowed_groups && %(groups)s::text[])"
)

# Тот же фильтр, но по денормализованной копии групп во фрагментах: он должен
# проверяться в том же сканировании, что и векторный индекс HNSW.
_CHUNK_ACCESS_FILTER = (
    "(cardinality(c.allowed_groups) = 0"
    " OR c.allowed_groups && %(groups)s::text[])"
)

_COUNT_QUERIES = {
    "documents": "SELECT count(*) FROM documents",
    "chunks": "SELECT count(*) FROM chunks",
}


@dataclass(frozen=True, slots=True)
class SearchHit:
    document_id: str
    title: str
    chunk_id: str
    position: int
    section_heading: str | None
    text: str
    score: float


def declared_embedding_dimension(settings: DatabaseSettings) -> int:
    """Возвращает размерность колонки chunks.embedding (N из vector(N))."""
    try:
        with connect(settings, register_vector_type=False) as connection:
            row = connection.execute(
                """
                SELECT atttypmod
                FROM pg_attribute
                WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'
                """
            ).fetchone()
    except psycopg_errors.UndefinedTable as error:
        raise ValueError(
            "Таблица chunks не найдена: схема БД не применилась. Проверьте "
            "права пользователя и содержимое app/db/schema.sql."
        ) from error

    if row is None or row[0] < 0:
        raise ValueError(
            "Не удалось определить размерность колонки chunks.embedding. "
            "Проверьте определение таблицы chunks в app/db/schema.sql."
        )
    return int(row[0])


class PostgresKnowledgeCatalog:
    """Хранилище знаний в PostgreSQL с поиском по векторам pgvector.

    Оценка в результатах поиска — косинусная близость в диапазоне [-1, 1],
    та же величина, что возвращает InMemorySearch для нормализованных
    векторов.

    Фильтр доступа проверяется в SQL по денормализованным группам фрагментов,
    поэтому поиск остаётся одним упорядоченным сканированием индекса HNSW.
    Сравниваются только фрагменты своего векторного пространства: векторы
    разных моделей между собой несопоставимы.
    """

    def __init__(
        self,
        settings: DatabaseSettings,
        *,
        expected_dimension: int,
        vector_space_id: str,
    ) -> None:
        if expected_dimension <= 0:
            raise ValueError("expected_dimension должен быть больше нуля")
        if not vector_space_id.strip():
            raise ValueError("vector_space_id не должен быть пустым")

        self._settings = settings
        self._expected_dimension = expected_dimension
        self._vector_space_id = vector_space_id
        self._iterative_scan_supported: bool | None = None

        ensure_schema(settings)
        declared_dimension = declared_embedding_dimension(settings)
        if declared_dimension != expected_dimension:
            raise ValueError(
                "Схема БД не совпадает с моделью эмбеддингов: "
                f"chunks.embedding объявлена как vector({declared_dimension}), "
                f"а модель возвращает {expected_dimension} измерений. "
                "Обновите vector(N) в app/db/schema.sql и пересоздайте "
                "таблицу chunks."
            )

    def upsert(self, document: KnowledgeDocument) -> CatalogWriteResult:
        document_id = document.document_id
        prepared = document.prepared
        self._check_chunks(prepared)

        with connect(self._settings) as connection, connection.transaction():
            current = connection.execute(
                """
                SELECT processing_fingerprint, source_type, allowed_groups
                FROM documents
                WHERE document_id = %s
                """,
                (document_id,),
            ).fetchone()

            if current is None:
                status = CatalogWriteStatus.CREATED
            elif (
                current[0] == document.processing_fingerprint
                and current[1] == document.metadata.source_type
                and frozenset(current[2]) == document.metadata.allowed_groups
            ):
                return CatalogWriteResult(
                    status=CatalogWriteStatus.UNCHANGED,
                    document_id=document_id,
                    chunk_count=len(prepared.chunks),
                    processing_fingerprint=document.processing_fingerprint,
                )
            else:
                status = CatalogWriteStatus.REPLACED

            connection.execute(
                """
                INSERT INTO documents (
                    document_id,
                    title,
                    source_path,
                    content_hash,
                    processing_fingerprint,
                    source_type,
                    allowed_groups
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (document_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    source_path = EXCLUDED.source_path,
                    content_hash = EXCLUDED.content_hash,
                    processing_fingerprint = EXCLUDED.processing_fingerprint,
                    source_type = EXCLUDED.source_type,
                    allowed_groups = EXCLUDED.allowed_groups,
                    updated_at = now()
                """,
                (
                    document_id,
                    prepared.source.title,
                    str(prepared.source.path),
                    document.content_hash,
                    document.processing_fingerprint,
                    document.metadata.source_type,
                    sorted(document.metadata.allowed_groups),
                ),
            )

            connection.execute(
                "DELETE FROM chunks WHERE document_id = %s",
                (document_id,),
            )
            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id,
                        document_id,
                        position,
                        text,
                        section_heading,
                        strategy_version,
                        vector_space_id,
                        allowed_groups,
                        embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            embedded.chunk.chunk_id,
                            document_id,
                            embedded.chunk.position,
                            embedded.chunk.text,
                            embedded.chunk.section_heading,
                            embedded.chunk.strategy_version,
                            embedded.vector_space_id,
                            sorted(document.metadata.allowed_groups),
                            Vector([float(value) for value in embedded.vector]),
                        )
                        for embedded in prepared.chunks
                    ],
                )

        return CatalogWriteResult(
            status=status,
            document_id=document_id,
            chunk_count=len(prepared.chunks),
            processing_fingerprint=document.processing_fingerprint,
        )

    def visible_documents(
        self,
        context: AccessContext,
    ) -> tuple[KnowledgeDocument, ...]:
        params = {"groups": sorted(context.groups)}

        with connect(self._settings) as connection:
            document_rows = connection.execute(
                """
                SELECT
                    d.document_id,
                    d.title,
                    d.source_path,
                    d.content_hash,
                    d.processing_fingerprint,
                    d.source_type,
                    d.allowed_groups
                FROM documents d
                WHERE {filter}
                ORDER BY d.document_id
                """.format(filter=_DOCUMENT_ACCESS_FILTER),
                params,
            ).fetchall()

            chunk_rows = connection.execute(
                """
                SELECT
                    c.document_id,
                    c.chunk_id,
                    c.position,
                    c.text,
                    c.section_heading,
                    c.strategy_version,
                    c.vector_space_id,
                    c.embedding
                FROM chunks c
                JOIN documents d ON d.document_id = c.document_id
                WHERE {filter}
                ORDER BY c.document_id, c.position
                """.format(filter=_DOCUMENT_ACCESS_FILTER),
                params,
            ).fetchall()

        chunks_by_document: dict[str, list[EmbeddedChunk]] = {}
        for row in chunk_rows:
            chunks_by_document.setdefault(row[0], []).append(
                _embedded_chunk_from_row(row)
            )

        return tuple(
            KnowledgeDocument(
                prepared=PreparedDocument(
                    source=SourceDocument(
                        document_id=row[0],
                        title=row[1],
                        path=Path(row[2]),
                    ),
                    chunks=tuple(chunks_by_document.get(row[0], ())),
                ),
                metadata=DocumentMetadata(
                    source_type=row[5],
                    allowed_groups=frozenset(row[6]),
                ),
                content_hash=row[3],
                processing_fingerprint=row[4],
            )
            for row in document_rows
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

    def search(
        self,
        query_vector: Sequence[float],
        context: AccessContext,
        *,
        limit: int = 3,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        if len(query_vector) != self._expected_dimension:
            raise ValueError(
                "Размерность вектора запроса не совпадает с размерностью "
                f"схемы: ожидалось {self._expected_dimension}, "
                f"получено {len(query_vector)}"
            )
        if limit <= 0:
            raise ValueError("Количество результатов должно быть больше нуля")

        params: dict[str, Any] = {
            "vector": Vector([float(value) for value in query_vector]),
            "groups": sorted(context.groups),
            "vector_space_id": self._vector_space_id,
            "limit": limit,
            "min_score": min_score,
        }

        with connect(self._settings) as connection:
            self._enable_iterative_scan(connection)
            rows = connection.execute(
                """
                SELECT
                    c.document_id,
                    d.title,
                    c.chunk_id,
                    c.position,
                    c.section_heading,
                    c.text,
                    1 - (c.embedding <=> %(vector)s) AS score
                FROM chunks c
                JOIN documents d ON d.document_id = c.document_id
                WHERE {filter}
                  AND c.vector_space_id = %(vector_space_id)s
                  -- Порог применяется до LIMIT, как в InMemorySearch: в выдачу
                  -- попадают первые limit результатов не ниже min_score.
                  AND (
                        %(min_score)s::double precision IS NULL
                        OR 1 - (c.embedding <=> %(vector)s) >= %(min_score)s
                      )
                ORDER BY c.embedding <=> %(vector)s
                LIMIT %(limit)s
                """.format(filter=_CHUNK_ACCESS_FILTER),
                params,
            ).fetchall()

        return [
            SearchHit(
                document_id=row[0],
                title=row[1],
                chunk_id=row[2],
                position=row[3],
                section_heading=row[4],
                text=row[5],
                score=float(row[6]),
            )
            for row in rows
        ]

    @property
    def document_count(self) -> int:
        return self._count("documents")

    @property
    def chunk_count(self) -> int:
        return self._count("chunks")

    def _enable_iterative_scan(self, connection: Connection[Any]) -> None:
        """Просит HNSW-индекс продолжать сканирование, пока фильтр доступа
        не наберёт нужное число строк.

        Без этого поиск с фильтром по группам может вернуть меньше
        результатов, чем запрошено: индекс останавливается на первом
        наборе кандидатов. Режим strict_order сохраняет порядок выдачи
        по расстоянию. Настройка появилась в pgvector 0.8, поэтому
        сначала проверяется её наличие.
        """
        if self._iterative_scan_supported is None:
            supported = connection.execute(
                "SELECT current_setting('hnsw.iterative_scan', true) IS NOT NULL"
            ).fetchone()[0]
            self._iterative_scan_supported = bool(supported)

        if self._iterative_scan_supported:
            connection.execute("SET LOCAL hnsw.iterative_scan = strict_order")

    def _count(self, table: str) -> int:
        query = _COUNT_QUERIES[table]
        with connect(self._settings) as connection:
            row = connection.execute(query).fetchone()
        return int(row[0])

    def _check_chunks(self, prepared: PreparedDocument) -> None:
        for embedded in prepared.chunks:
            actual_dimension = len(embedded.vector)
            if actual_dimension != self._expected_dimension:
                raise ValueError(
                    f"Вектор фрагмента {embedded.chunk.chunk_id} имеет "
                    f"размерность {actual_dimension}, а схема БД ожидает "
                    f"{self._expected_dimension}. Проверьте выбранную модель "
                    "эмбеддингов и колонку chunks.embedding."
                )
            if embedded.vector_space_id != self._vector_space_id:
                raise ValueError(
                    f"Фрагмент {embedded.chunk.chunk_id} принадлежит "
                    f"пространству {embedded.vector_space_id!r}, а хранилище "
                    f"настроено на {self._vector_space_id!r}. Векторы разных "
                    "пространств несопоставимы: пересчитайте документы "
                    "выбранной моделью."
                )


def _embedded_chunk_from_row(row: Sequence[Any]) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk=DocumentChunk(
            chunk_id=row[1],
            document_id=row[0],
            position=row[2],
            text=row[3],
            section_heading=row[4],
            strategy_version=row[5],
        ),
        vector=tuple(float(value) for value in row[7].to_list()),
        vector_space_id=row[6],
    )
