import re
from typing import Protocol

from app.knowledge.models import AccessContext
from app.rag.context import ContextBuilder
from app.rag.generator import GeneratedText, NO_ANSWER
from app.rag.models import PreparedContext, RAGAnswer, AnswerStatus


CITATION_PATTERN = re.compile(r"\[(S[1-9][0-9]*)\]")
UNVERIFIED_ANSWER = "Не удалось подтвердить ответ по найденным источникам."


class TextGenerator(Protocol):
    def generate(self, prepared: PreparedContext) -> GeneratedText: ...


class RAGService:
    def __init__(self, builder: ContextBuilder, generator: TextGenerator) -> None:
        self._builder = builder
        self._generator = generator

    def answer(self, query: str, context: AccessContext) -> RAGAnswer:
        prepared = self._builder.build(query, context)
        if not prepared.has_sources:
            return RAGAnswer(AnswerStatus.NO_ANSWER, NO_ANSWER, (), None, None, None)

        generated = self._generator.generate(prepared)
        if generated.text == NO_ANSWER:
            return RAGAnswer(
                AnswerStatus.NO_ANSWER, NO_ANSWER, (), generated.model,
                generated.input_tokens, generated.output_tokens,
            )

        cited_labels = set(CITATION_PATTERN.findall(generated.text))
        allowed_labels = {source.label for source in prepared.sources}
        if not cited_labels or not cited_labels <= allowed_labels:
            return RAGAnswer(
                AnswerStatus.UNVERIFIED, UNVERIFIED_ANSWER, (), generated.model,
                generated.input_tokens, generated.output_tokens,
            )

        cited_sources = tuple(
            source for source in prepared.sources if source.label in cited_labels
        )
        return RAGAnswer(
            AnswerStatus.ANSWERED, generated.text, cited_sources, generated.model,
            generated.input_tokens, generated.output_tokens,
        )