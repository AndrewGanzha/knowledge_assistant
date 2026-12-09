from app.knowledge.access import DocumentAccessPolicy
from app.knowledge.models import AccessContext, DocumentMetadata


def main() -> None:
    policy = DocumentAccessPolicy()
    documents = (
        (
            "retail-sales-policy",
            DocumentMetadata(
                source_type="policy",
                allowed_groups=frozenset({"retail_sales"}),
            ),
        ),
        (
            "corporate-sales-policy",
            DocumentMetadata(
                source_type="policy",
                allowed_groups=frozenset({"corporate_sales", "legal"}),
            ),
        ),
        (
            "sales-faq",
            DocumentMetadata(
                source_type="faq",
            ),
        ),
    )
    contexts = (
        (
            "Розничные продажи",
            AccessContext(
                groups=frozenset({"retail_sales"}),
            ),
        ),
        (
            "Корпоративные продажи",
            AccessContext(
                groups=frozenset({"corporate_sales"}),
            ),
        ),
        (
            "Юридический отдел",
            AccessContext(
                groups=frozenset({"legal"}),
            ),
        ),
        (
            "Служба поддержки",
            AccessContext(
                groups=frozenset({"support"}),
            ),
        ),
    )

    for context_name, context in contexts:
        visible = [
            document_name
            for document_name, metadata in documents
            if policy.can_read(metadata, context)
        ]
        print(f"{context_name}: {', '.join(visible)}")


if __name__ == "__main__":
    main()