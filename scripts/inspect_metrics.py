from app.search.metrics import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
    normalize,
    vector_norm,
)


def print_comparison(
    title: str,
    query: list[float],
    candidate: list[float],
) -> None:
    print(f"\n{title}")
    print(f"Скалярное произведение: {dot_product(query, candidate):.4f}")
    print(f"Косинусная близость: {cosine_similarity(query, candidate):.4f}")
    print(f"Евклидово расстояние: {euclidean_distance(query, candidate):.4f}")


def main() -> None:
    query = [1.0, 0.0]
    same_direction = [2.0, 0.0]
    nearby = [0.8, 0.2]
    opposite = [-1.0, 0.0]

    print_comparison("То же направление", query, same_direction)
    print_comparison("Близкое направление", query, nearby)
    print_comparison("Противоположное направление", query, opposite)

    normalized = normalize(same_direction)
    print("\nПосле нормализации")
    print("Вектор:", normalized.tolist())
    print(f"Длина: {vector_norm(normalized):.4f}")
    print(f"Скалярное произведение: {dot_product(query, normalized):.4f}")
    print(f"Косинусная близость: {cosine_similarity(query, normalized):.4f}")


if __name__ == "__main__":
    main()