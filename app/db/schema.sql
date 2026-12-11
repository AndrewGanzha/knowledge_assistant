-- Схема хранилища знаний: документы, их фрагменты и векторы фрагментов.
-- Размерность вектора соответствует app/embeddings/models.py
-- (SELECTED_EMBEDDING_MODEL: rubert-tiny2, 312 измерений).
-- При смене модели с другой размерностью обновите vector(N) и пересоздайте
-- таблицу chunks: DELETE FROM chunks; ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(N);
-- затем пересоберите индекс.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    document_id            text PRIMARY KEY,
    title                  text NOT NULL,
    source_path            text NOT NULL,
    content_hash           text NOT NULL,
    processing_fingerprint text NOT NULL,
    source_type            text NOT NULL,
    allowed_groups         text[] NOT NULL DEFAULT '{}',
    created_at             timestamptz NOT NULL DEFAULT now(),
    updated_at             timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id         text PRIMARY KEY,
    document_id      text NOT NULL
                     REFERENCES documents (document_id) ON DELETE CASCADE,
    position         integer NOT NULL,
    text             text NOT NULL,
    section_heading  text,
    strategy_version text NOT NULL,
    vector_space_id  text NOT NULL,
    -- Копия documents.allowed_groups: фильтр доступа должен проверяться
    -- внутри векторного индекса, иначе поиск не сможет им воспользоваться.
    -- Синхронизируется записью фрагментов в PostgresKnowledgeCatalog.upsert.
    allowed_groups   text[] NOT NULL DEFAULT '{}',
    embedding        vector(312) NOT NULL,
    UNIQUE (document_id, position)
);

-- Приближённый поиск по косинусной близости: векторы модели нормализованы,
-- поэтому косинус и скалярное произведение дают одинаковый порядок.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
