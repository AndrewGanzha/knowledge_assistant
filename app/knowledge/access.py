from app.knowledge.models import AccessContext, DocumentMetadata


class DocumentAccessPolicy:
    @staticmethod
    def can_read(
        metadata: DocumentMetadata,
        context: AccessContext,
    ) -> bool:
        if not metadata.allowed_groups:
            return True
        return bool(metadata.allowed_groups & context.groups)