from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EmbeddingModelConfig:
    name: str
    model_id: str
    revision: str
    dimension: int
    query_prefix: str
    document_prefix: str
    normalize_embeddings: bool
    vector_space_id: str

E5_SMALL = EmbeddingModelConfig(
    name="e5-small",
    model_id="intfloat/multilingual-e5-small",
    revision="0e60b8d9d2166d80387f86e3b48ec9ced55f4d15",
    dimension=384,
    query_prefix="query: ",
    document_prefix="passage: ",
    normalize_embeddings=True,
    vector_space_id="e5-small-0e60b8d9-query-passage-normalized-v1",
)

RUBERT_TINY2 = EmbeddingModelConfig(
    name="rubert-tiny2",
    model_id="cointegrated/rubert-tiny2",
    revision="e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
    dimension=312,
    query_prefix="",
    document_prefix="",
    normalize_embeddings=True,
    vector_space_id="rubert-tiny2-e8ed3b0c-plain-normalized-v1",
)

SELECTED_EMBEDDING_MODEL = RUBERT_TINY2
