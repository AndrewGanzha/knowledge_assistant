from sqlalchemy import or_
from sqlalchemy.dialects.postgresql import array
from sqlalchemy.sql.elements import ColumnElement

from app.database.models import KnowledgeDocumentRow
from app.knowledge.models import AccessContext


def build_access_condition(context: AccessContext) -> ColumnElement[bool]:
    allowed_groups = KnowledgeDocumentRow.metadata_json["allowed_groups"]
    if not context.groups:
        return allowed_groups == []
    return or_(
        allowed_groups == [],
        allowed_groups.has_any(array(sorted(context.groups))),
    )