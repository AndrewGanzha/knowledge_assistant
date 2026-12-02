from app.documents.base import DocumentExtractor, TextChunker
from app.documents.models import (
    EmbeddedChunk,
    PreparedDocument,
    SourceDocument,
)
from app.embeddings.base import EmbeddingProvider


class DocumentPipeline:
    def __init__(
        self,
        extractor: DocumentExtractor,
        chunker: TextChunker,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self._extractor = extractor
        self._chunker = chunker
        self._embedding_provider = embedding_provider

    def prepare(self, source: SourceDocument) -> PreparedDocument:
        extracted = self._extractor.extract(source)
        if extracted.document_id != source.document_id:
            raise ValueError("Экстрактор изменил идентификатор документа")
        if not extracted.text.strip():
            raise ValueError("Из документа не удалось получить текст")

        chunks = self._chunker.split(extracted)
        if not chunks:
            raise ValueError("Документ не содержит фрагментов для поиска")

        chunk_ids = [chunk.chunk_id for chunk in chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Идентификаторы фрагментов не должны повторяться")

        for position, chunk in enumerate(chunks):
            if chunk.document_id != source.document_id:
                raise ValueError("Фрагмент связан с другим документом")
            if chunk.position != position:
                raise ValueError("Позиции фрагментов должны идти по порядку")
            if not chunk.text.strip():
                raise ValueError("Пустой фрагмент нельзя преобразовать в вектор")

        vectors = self._embedding_provider.embed_documents(
            [chunk.text for chunk in chunks]
        )
        if len(vectors) != len(chunks):
            raise ValueError("Количество векторов не совпадает с числом фрагментов")

        config = self._embedding_provider.config
        embedded_chunks: list[EmbeddedChunk] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != config.dimension:
                raise ValueError(
                    f"Для фрагмента {chunk.chunk_id} ожидался вектор "
                    f"из {config.dimension} чисел, получено {len(vector)}"
                )
            embedded_chunks.append(
                EmbeddedChunk(
                    chunk=chunk,
                    vector=tuple(float(value) for value in vector),
                    vector_space_id=config.vector_space_id,
                )
            )

        return PreparedDocument(
            source=source,
            chunks=tuple(embedded_chunks),
        )