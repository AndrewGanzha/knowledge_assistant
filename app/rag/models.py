from dataclasses import dataclass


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