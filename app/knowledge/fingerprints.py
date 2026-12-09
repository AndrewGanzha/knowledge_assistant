import hashlib
import json

from app.documents.models import PreparedDocument
from app.knowledge.models import DocumentMetadata, KnowledgeDocument


def build_knowledge_document(
    prepared: PreparedDocument,
    metadata: DocumentMetadata,
) -> KnowledgeDocument:
    try:
        source_bytes = prepared.source.path.read_bytes()
    except OSError as error:
        raise ValueError("Не удалось прочитать исходный файл для хеширования") from error

    content_hash = hashlib.sha256(source_bytes).hexdigest()
    fingerprint_data = {
        "content_hash": content_hash,
        "chunks": [
            {
                "chunk_id": embedded.chunk.chunk_id,
                "text": embedded.chunk.text,
                "strategy_version": embedded.chunk.strategy_version,
                "vector_space_id": embedded.vector_space_id,
            }
            for embedded in prepared.chunks
        ],
    }
    fingerprint_json = json.dumps(
        fingerprint_data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    processing_fingerprint = hashlib.sha256(
        fingerprint_json.encode("utf-8")
    ).hexdigest()

    return KnowledgeDocument(
        prepared=prepared,
        metadata=metadata,
        content_hash=content_hash,
        processing_fingerprint=processing_fingerprint,
    )