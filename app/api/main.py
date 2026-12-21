from functools import lru_cache
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from openai import OpenAIError
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.database.connection import SessionFactory
from app.database.models import DocumentVersionRow, KnowledgeChunkRow, KnowledgeDocumentRow
from app.embeddings.local import LocalEmbeddingProvider
from app.knowledge.models import AccessContext
from app.rag.context import ContextBuilder
from app.rag.generator import ProxyAPIGenerator
from app.rag.service import RAGService
from app.search.access import build_access_condition
from app.search.full_text import PostgresFullTextSearch
from app.search.hybrid import HybridSearch
from app.search.postgres import PostgresVectorSearch
from app.rag.rewriter import ProxyAPIQueryRewriter


app = FastAPI(title="Knowledge Assistant")
DEMO_CONTEXT = AccessContext(groups=frozenset({"support"}))


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)


class SourceLink(BaseModel):
    label: str
    document_id: str
    chunk_id: str
    title: str
    section_heading: str | None
    url: str


class AskResponse(BaseModel):
    status: str
    search_query: str
    answer: str
    rewrite_model: str | None
    rewrite_input_tokens: int | None
    rewrite_output_tokens: int | None
    model: str | None
    input_tokens: int | None
    output_tokens: int | None
    sources: list[SourceLink]


class SourceDetails(BaseModel):
    document_id: str
    chunk_id: str
    title: str
    section_heading: str | None
    text: str


@lru_cache(maxsize=1)
def get_service() -> RAGService:
    provider = LocalEmbeddingProvider()
    search = HybridSearch(PostgresVectorSearch(provider), PostgresFullTextSearch())
    return RAGService(
        ContextBuilder(search),
        ProxyAPIQueryRewriter.from_env(),
        ProxyAPIGenerator.from_env(),
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Вопрос не должен быть пустым")
    try:
        result = get_service().answer(request.query, DEMO_CONTEXT)
    except (OpenAIError, RuntimeError) as error:
        raise HTTPException(status_code=502, detail="Не удалось получить ответ модели") from error

    links = [
        SourceLink(
            label=source.label,
            document_id=source.document_id,
            chunk_id=source.chunk_id,
            title=source.document_title,
            section_heading=source.section_heading,
            url=f"/sources/{quote(source.chunk_id, safe='')}",
        )
        for source in result.sources
    ]
    return AskResponse(
        status=result.status.value,
        search_query=result.search_query,
        answer=result.answer,
        rewrite_model=result.rewrite_model,
        rewrite_input_tokens=result.rewrite_input_tokens,
        rewrite_output_tokens=result.rewrite_output_tokens,
        model=result.model,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        sources=links,
    )


@app.get("/sources/{chunk_id}", response_model=SourceDetails)
def get_source(chunk_id: str) -> SourceDetails:
    statement = (
        select(
            DocumentVersionRow.document_id,
            KnowledgeChunkRow.chunk_id,
            KnowledgeDocumentRow.title,
            KnowledgeChunkRow.section_heading,
            KnowledgeChunkRow.text,
        )
        .select_from(KnowledgeChunkRow)
        .join(DocumentVersionRow, KnowledgeChunkRow.version_id == DocumentVersionRow.id)
        .join(KnowledgeDocumentRow, DocumentVersionRow.document_id == KnowledgeDocumentRow.document_id)
        .where(
            KnowledgeChunkRow.chunk_id == chunk_id,
            DocumentVersionRow.is_current.is_(True),
            build_access_condition(DEMO_CONTEXT),
        )
    )
    with SessionFactory() as session:
        row = session.execute(statement).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Источник не найден")
    return SourceDetails(
        document_id=row.document_id,
        chunk_id=row.chunk_id,
        title=row.title,
        section_heading=row.section_heading,
        text=row.text,
    )
