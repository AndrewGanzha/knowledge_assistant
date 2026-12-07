import re
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from app.documents.models import (
    ExtractedDocument,
    SourceDocument,
    TextSection,
)


_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)]\([^)]+\)")


def _validate_source(source: SourceDocument, *, suffix: str) -> None:
    if not source.path.exists():
        raise FileNotFoundError(f"Файл не найден: {source.path}")
    if not source.path.is_file():
        raise ValueError(f"Ожидался файл: {source.path}")
    if source.path.suffix.lower() != suffix:
        raise ValueError(f"Ожидался файл с расширением {suffix}")


def _read_utf8(source: SourceDocument, *, suffix: str) -> str:
    _validate_source(source, suffix=suffix)
    try:
        text = source.path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError as error:
        raise ValueError("Файл должен быть сохранён в UTF-8") from error

    if not text:
        raise ValueError("Файл не должен быть пустым")
    return text


def _build_extracted_document(
    source: SourceDocument,
    sections: list[TextSection],
) -> ExtractedDocument:
    if not sections:
        raise ValueError("В документе не найден текст для поиска")

    full_text = "\n\n".join(
        f"{section.heading}\n{section.text}"
        if section.heading
        else section.text
        for section in sections
    )
    return ExtractedDocument(
        document_id=source.document_id,
        title=source.title,
        source_path=source.path,
        text=full_text,
        sections=tuple(sections),
    )


class MarkdownExtractor:
    def extract(self, source: SourceDocument) -> ExtractedDocument:
        raw_text = _read_utf8(source, suffix=".md")
        sections: list[TextSection] = []
        heading: str | None = None
        body_lines: list[str] = []

        def append_section() -> None:
            body = " ".join(" ".join(body_lines).split())
            if not body:
                return
            sections.append(
                TextSection(
                    position=len(sections),
                    heading=heading,
                    text=body,
                )
            )

        for line in raw_text.splitlines():
            match = _MARKDOWN_HEADING.match(line)
            if match:
                append_section()
                heading = match.group(1).strip()
                body_lines = []
                continue

            cleaned_line = _MARKDOWN_LINK.sub(r"\1", line).strip()
            if cleaned_line:
                body_lines.append(cleaned_line)

        append_section()
        return _build_extracted_document(source, sections)


class DocxExtractor:
    def extract(self, source: SourceDocument) -> ExtractedDocument:
        _validate_source(source, suffix=".docx")
        try:
            document = Document(source.path)
        except (BadZipFile, PackageNotFoundError, ValueError) as error:
            raise ValueError("Не удалось открыть DOCX-документ") from error

        sections: list[TextSection] = []
        heading: str | None = None
        body_parts: list[str] = []

        def append_section() -> None:
            body = " ".join(body_parts).strip()
            if not body:
                return
            sections.append(
                TextSection(
                    position=len(sections),
                    heading=heading,
                    text=body,
                )
            )

        for paragraph in document.paragraphs:
            text = " ".join(paragraph.text.split())
            if not text:
                continue

            style_name = paragraph.style.name if paragraph.style else ""
            style_id = paragraph.style.style_id if paragraph.style else ""
            if style_name.startswith("Heading") or style_id.startswith("Heading"):
                append_section()
                heading = text
                body_parts = []
                continue

            if style_name.startswith("List") or style_id.startswith("List"):
                text = f"• {text}"
            body_parts.append(text)

        append_section()
        return _build_extracted_document(source, sections)