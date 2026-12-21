import re

from app.knowledge.models import AccessContext
from app.rag.models import ContextSource, PreparedContext
from app.search.hybrid import HybridSearch, HybridSearchResult


WORD_PATTERN = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")


class ContextBuilder:
    def __init__(
        self,
        search: HybridSearch,
        *,
        candidate_limit: int = 10,
        max_sources: int = 4,
        max_context_words: int = 300,
        duplicate_threshold: float = 0.85,
    ) -> None:
        if candidate_limit <= 0:
            raise ValueError("Количество кандидатов должно быть больше нуля")
        if max_sources <= 0:
            raise ValueError("Количество источников должно быть больше нуля")
        if max_context_words <= 0:
            raise ValueError("Размер контекста должен быть больше нуля")
        if not 0 <= duplicate_threshold <= 1:
            raise ValueError("Порог дубликатов должен находиться между 0 и 1")
        self._search = search
        self._candidate_limit = candidate_limit
        self._max_sources = max_sources
        self._max_context_words = max_context_words
        self._duplicate_threshold = duplicate_threshold

    def build(
        self,
        query: str,
        context: AccessContext,
        *,
        search_query: str | None = None,
    ) -> PreparedContext:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Вопрос не должен быть пустым")

        clean_search_query = clean_query if search_query is None else search_query.strip()
        if not clean_search_query:
            raise ValueError("Поисковый запрос не должен быть пустым")

        candidates = self._search.search(clean_search_query, context, limit=self._candidate_limit)

        selected: list[ContextSource] = []
        blocks: list[str] = []
        used_words = 0
        selected: list[ContextSource] = []
        blocks: list[str] = []
        used_words = 0

        for candidate in candidates:
            if len(selected) >= self._max_sources:
                break
            if self._is_duplicate(candidate, selected):
                continue

            source = self._as_source(candidate, label=f"S{len(selected) + 1}")
            block = self._format_source(source)
            block_words = self._word_count(block)
            if used_words + block_words > self._max_context_words:
                continue

            selected.append(source)
            blocks.append(block)
            used_words += block_words

        return PreparedContext(
            query=clean_query,
            search_query=clean_search_query,
            sources=tuple(selected),
            text="\n\n".join(blocks),
            candidate_count=len(candidates),
            omitted_count=len(candidates) - len(selected),
            word_count=used_words,
        )

    def _is_duplicate(
        self,
        candidate: HybridSearchResult,
        selected: list[ContextSource],
    ) -> bool:
        candidate_words = self._normalized_words(candidate.text)
        if not candidate_words:
            return True
        for source in selected:
            source_words = self._normalized_words(source.text)
            shared = len(candidate_words & source_words)
            similarity = shared / min(len(candidate_words), len(source_words))
            if similarity >= self._duplicate_threshold:
                return True
        return False

    @staticmethod
    def _as_source(candidate: HybridSearchResult, *, label: str) -> ContextSource:
        return ContextSource(
            label=label,
            chunk_id=candidate.chunk_id,
            document_id=candidate.document_id,
            document_title=candidate.document_title,
            section_heading=candidate.section_heading,
            text=candidate.text,
            search_score=candidate.score,
        )

    @staticmethod
    def _format_source(source: ContextSource) -> str:
        heading = source.section_heading or "Без заголовка"
        return f"[{source.label}] {source.document_title} — {heading}\n{source.text}"

    @staticmethod
    def _normalized_words(text: str) -> frozenset[str]:
        return frozenset(word.lower() for word in WORD_PATTERN.findall(text))

    @staticmethod
    def _word_count(text: str) -> int:
        return len(WORD_PATTERN.findall(text))