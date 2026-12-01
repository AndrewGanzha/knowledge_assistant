from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


Vector = NDArray[np.float32]


def as_vector(values: Sequence[float]) -> Vector:
    vector = np.asarray(values, dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Ожидается непустой одномерный вектор")
    return vector


def _as_pair(
    left: Sequence[float],
    right: Sequence[float],
) -> tuple[Vector, Vector]:
    left_vector = as_vector(left)
    right_vector = as_vector(right)
    if left_vector.shape != right_vector.shape:
        raise ValueError("Нельзя сравнить векторы разной размерности")
    return left_vector, right_vector


def vector_norm(values: Sequence[float]) -> float:
    return float(np.linalg.norm(as_vector(values)))


def normalize(values: Sequence[float]) -> Vector:
    vector = as_vector(values)
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Нулевой вектор нельзя нормализовать")
    return vector / norm


def dot_product(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    left_vector, right_vector = _as_pair(left, right)
    return float(np.dot(left_vector, right_vector))


def cosine_similarity(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    left_vector, right_vector = _as_pair(left, right)
    denominator = np.linalg.norm(left_vector) * np.linalg.norm(right_vector)
    if denominator == 0:
        raise ValueError("Косинусная близость не определена для нулевого вектора")
    return float(np.dot(left_vector, right_vector) / denominator)


def euclidean_distance(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    left_vector, right_vector = _as_pair(left, right)
    return float(np.linalg.norm(left_vector - right_vector))