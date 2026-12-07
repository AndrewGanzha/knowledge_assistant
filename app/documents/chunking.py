import re
from dataclasses import dataclass

from app.documents.models import (
    DocumentChunk,
    ExtractedDocument,
    TextSection,
)


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    max_words: int
    overlap_words: int
    strategy_version: str

    def __post_init__(self) -> None:
        if self.max_words <= 0:
            raise ValueError("max_words должен быть больше нуля")
        if self.overlap_words < 0:
            raise ValueError("overlap_words не должен быть отрицательным")
        if self.overlap_words >= self.max_words:
            raise ValueError("overlap_words должен быть меньше max_words")
        if not self.strategy_version.strip():
            raise ValueError("strategy_version не должен быть пустым")


DEFAULT_CHUNKING_CONFIG = ChunkingConfig(
    max_words=60,
    overlap_words=12,
    strategy_version="structure-word-window-v1",
)


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def _split_into_units(text: str, *, max_words: int) -> list[str]:
    units: list[str] = []
    for sentence in _SENTENCE_BOUNDARY.split(text.strip()):
        words = sentence.split()
        if not words:
            continue
        for start in range(0, len(words), max_words):
            units.append(" ".join(words[start : start + max_words]))
    return units


class StructuredWordChunker:
    def __init__(
        self,
        config: ChunkingConfig = DEFAULT_CHUNKING_CONFIG,
    ) -> None:
        self._config = config

    @property
    def config(self) -> ChunkingConfig:
        return self._config

    def split(self, document: ExtractedDocument) -> list[DocumentChunk]:
        sections = document.sections or (
            TextSection(position=0, heading=None, text=document.text),
        )
        chunks: list[DocumentChunk] = []

        for section in sections:
            heading_words = section.heading.split() if section.heading else []
            body_limit = self._config.max_words - len(heading_words)
            if body_limit <= self._config.overlap_words:
                raise ValueError(
                    "Заголовок слишком длинный для выбранного размера фрагмента"
                )

            units = _split_into_units(section.text, max_words=body_limit)
            start = 0

            while start < len(units):
                selected_units: list[str] = []
                selected_word_count = 0
                end = start
                while end < len(units):
                    unit_word_count = len(units[end].split())
                    if selected_units and (
                        selected_word_count + unit_word_count > body_limit
                    ):
                        break
                    selected_units.append(units[end])
                    selected_word_count += unit_word_count
                    end += 1

                body = " ".join(selected_units)
                text = f"{section.heading}\n{body}" if section.heading else body
                position = len(chunks)
                chunks.append(
                    DocumentChunk(
                        chunk_id=(
                            f"{document.document_id}:"
                            f"{self._config.strategy_version}:"
                            f"chunk-{position + 1:04d}"
                        ),
                        document_id=document.document_id,
                        position=position,
                        text=text,
                        section_heading=section.heading,
                        strategy_version=self._config.strategy_version,
                    )
                )
                if end == len(units):
                    break

                overlap_word_count = 0
                next_start = end
                while next_start > start:
                    next_start -= 1
                    overlap_word_count += len(units[next_start].split())
                    if overlap_word_count >= self._config.overlap_words:
                        break
                start = next_start if next_start > start else end

        return chunks