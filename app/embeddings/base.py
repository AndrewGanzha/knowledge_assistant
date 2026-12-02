from typing import Protocol

from app.embeddings.models import EmbeddingModelConfig


class EmbeddingProvider(Protocol):
    @property
    def config(self) -> EmbeddingModelConfig: ...

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...