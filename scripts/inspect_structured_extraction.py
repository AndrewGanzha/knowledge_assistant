from pathlib import Path

from app.documents.models import ExtractedDocument, SourceDocument
from app.documents.structured import DocxExtractor, MarkdownExtractor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "data" / "source_documents"


def print_document(label: str, document: ExtractedDocument) -> None:
    print(label)
    for section in document.sections:
        heading = section.heading or "Без заголовка"
        print(f"  {section.position + 1}. {heading}")
        print(f"     {section.text}")


def main() -> None:
    markdown_source = SourceDocument(
        document_id="support-policy",
        title="Регламент службы поддержки",
        path=SOURCE_DIR / "support-policy.md",
    )
    docx_source = SourceDocument(
        document_id="delivery-faq",
        title="Вопросы о доставке",
        path=SOURCE_DIR / "delivery-faq.docx",
    )

    markdown_document = MarkdownExtractor().extract(markdown_source)
    docx_document = DocxExtractor().extract(docx_source)

    print_document("Markdown:", markdown_document)
    print()
    print_document("DOCX:", docx_document)


if __name__ == "__main__":
    main()