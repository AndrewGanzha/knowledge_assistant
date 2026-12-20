from dataclasses import dataclass
from enum import StrEnum

@dataclass(frozen=True, slots=True)
class ContextSource:
    label: str
    chunk_id: str
    document_id: str
    document_title: str
    section_heading: str | None
    text: str
    search_score: float


@dataclass(frozen=True, slots=True)
class PreparedContext:
    query: str
    sources: tuple[ContextSource, ...]
    text: str
    candidate_count: int
    omitted_count: int
    word_count: int

    @property
    def has_sources(self) -> bool:
        return bool(self.sources)


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    NO_ANSWER = "no_answer"
    UNVERIFIED = "unverified"


@dataclass(frozen=True, slots=True)
class RAGAnswer:
    status: AnswerStatus
    answer: str
    sources: tuple[ContextSource, ...]
    model: str | None
    input_tokens: int | None
    output_tokens: int | None