from sentence_transformers import SentenceTransformer


class LocalEmbeddingProvider:
    model_id = "intfloat/multilingual-e5-small"
    model_revision = "0e60b8d9d2166d80387f86e3b48ec9ced55f4d15"

    def __init__(self) -> None:
        self._model = SentenceTransformer(
            self.model_id,
            revision=self.model_revision,
            device="cpu",
        )

    def embed_query(self, text: str) -> list[float]:
        prepared_text = f"query: {text.strip()}"
        vector = self._model.encode(
            prepared_text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prepared_texts = [f"passage: {text.strip()}" for text in texts]
        vectors = self._model.encode(
            prepared_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors.tolist()