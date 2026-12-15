from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChunkSearchResult:
    chunk_id: str
    document_id: str
    document_title: str
    section_heading: str | None
    text: str
    score: float