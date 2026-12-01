from math import sqrt

from app.embeddings.local import LocalEmbeddingProvider


def main() -> None:
    provider = LocalEmbeddingProvider()
    text = "Как вернуть деньги за отменённый заказ?"
    vector = provider.embed_query(text)
    vector_length = sqrt(sum(value * value for value in vector))

    print("Модель:", provider.model_id)
    print("Ревизия:", provider.model_revision)
    print("Исходный текст:", text)
    print("Размерность:", len(vector))
    print("Длина нормализованного вектора:", round(vector_length, 6))
    print("Первые восемь значений:")
    print([round(value, 6) for value in vector[:8]])


if __name__ == "__main__":
    main()