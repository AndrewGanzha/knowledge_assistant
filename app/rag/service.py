import re
from typing import Protocol

from app.knowledge.models import AccessContext
from app.rag.context import ContextBuilder
from app.rag.generator import GeneratedText, NO_ANSWER
from app.rag.models import PreparedContext, RAGAnswer, AnswerStatus
from app.rag.rewriter import RewriteResult


CITATION_PATTERN = re.compile(r"\[(S[1-9][0-9]*)\]")
UNVERIFIED_ANSWER = "Не удалось подтвердить ответ по найденным источникам."


class TextGenerator(Protocol):
    def generate(self, prepared: PreparedContext) -> GeneratedText: ...


class QueryRewriter(Protocol):
    def rewrite(self, query: str) -> RewriteResult: ...


class RAGService:
    def __init__(
        self,
        builder: ContextBuilder,
        rewriter: QueryRewriter,
        generator: TextGenerator,
    ) -> None:
        self._builder = builder
        self._rewriter = rewriter
        self._generator = generator

    def answer(self, query: str, context: AccessContext) -> RAGAnswer:
        rewritten = self._rewriter.rewrite(query)
        prepared = self._builder.build(query, context, search_query=rewritten.search_query)
        if not prepared.has_sources:
            return RAGAnswer(
                status=AnswerStatus.NO_ANSWER,
                answer=NO_ANSWER,
                search_query=prepared.search_query,
                sources=(),
                rewrite_model=rewritten.model,
                rewrite_input_tokens=rewritten.input_tokens,
                rewrite_output_tokens=rewritten.output_tokens,
                model=None,
                input_tokens=None,
                output_tokens=None,
            )

        generated = self._generator.generate(prepared)
        if generated.text == NO_ANSWER:
            return RAGAnswer(
                status=AnswerStatus.NO_ANSWER,
                answer=NO_ANSWER,
                search_query=prepared.search_query,
                sources=(),
                rewrite_model=rewritten.model,
                rewrite_input_tokens=rewritten.input_tokens,
                rewrite_output_tokens=rewritten.output_tokens,
                model=generated.model,
                input_tokens=generated.input_tokens,
                output_tokens=generated.output_tokens,
            )

        cited_labels = set(CITATION_PATTERN.findall(generated.text))
        allowed_labels = {source.label for source in prepared.sources}
        if not cited_labels or not cited_labels <= allowed_labels:
            return RAGAnswer(
                status=AnswerStatus.UNVERIFIED,
                answer=UNVERIFIED_ANSWER,
                search_query=prepared.search_query,
                sources=(),
                rewrite_model=rewritten.model,
                rewrite_input_tokens=rewritten.input_tokens,
                rewrite_output_tokens=rewritten.output_tokens,
                model=generated.model,
                input_tokens=generated.input_tokens,
                output_tokens=generated.output_tokens,
            )

        cited_sources = tuple(
            source for source in prepared.sources if source.label in cited_labels
        )
        return RAGAnswer(
            status=AnswerStatus.ANSWERED,
            answer=generated.text,
            search_query=prepared.search_query,
            sources=cited_sources,
            rewrite_model=rewritten.model,
            rewrite_input_tokens=rewritten.input_tokens,
            rewrite_output_tokens=rewritten.output_tokens,
            model=generated.model,
            input_tokens=generated.input_tokens,
            output_tokens=generated.output_tokens,
        )