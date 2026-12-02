from sentence_transformers import SentenceTransformer

from app.embeddings.models import SELECTED_EMBEDDING_MODEL, EmbeddingModelConfig


class LocalEmbeddingProvider:
    def __init__(self, config: EmbeddingModelConfig = SELECTED_EMBEDDING_MODEL) -> None:
        self._config = config
        self._model = SentenceTransformer(
            config.model_id,
            revision=config.revision,
            device="cpu",
        )

        actual_dimension = self._model.get_embedding_dimension()
        if actual_dimension != config.dimension:
            raise ValueError(
                "Размерность модели не совпадает с её конфигурацией: "
                f"ожидалось {config.dimension}, получено {actual_dimension}"
            )

    @property
    def config(self) -> EmbeddingModelConfig:
        return self._config

    @property
    def model_id(self) -> str:
        return self._config.model_id

    @property
    def model_revision(self) -> str:
        return self._config.revision

    def _prepare_text(self, text: str, *, prefix: str) -> str:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Текст для создания вектора не должен быть пустым")
        return f"{prefix}{clean_text}"

    def embed_query(self, text: str) -> list[float]:
        prepared_text = self._prepare_text(
            text,
            prefix=self._config.query_prefix,
        )
        vector = self._model.encode(
            prepared_text,
            normalize_embeddings=self._config.normalize_embeddings,
            convert_to_numpy=True,
        )
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        prepared_texts = [
            self._prepare_text(text, prefix=self._config.document_prefix)
            for text in texts
        ]
        vectors = self._model.encode(
            prepared_texts,
            normalize_embeddings=self._config.normalize_embeddings,
            convert_to_numpy=True,
        )
        return vectors.tolist()