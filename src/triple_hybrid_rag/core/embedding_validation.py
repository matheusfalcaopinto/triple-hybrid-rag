"""Validate provider vectors before normalization, query execution, or persistence."""

from collections.abc import Sequence
from math import isfinite
from numbers import Real


def validate_embedding_batch(vectors: Sequence[Sequence[float]], count: int) -> None:
    if len(vectors) != count:
        raise ValueError(f"Embedding response must contain {count} vectors")
    dimensions = len(vectors[0]) if vectors else 0
    for vector in vectors:
        if not vector or len(vector) != dimensions:
            raise ValueError("Embedding vectors must have matching nonzero dimensions")
        if any(
            isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            for value in vector
        ):
            raise ValueError("Embedding vectors must contain finite numeric values")
        if not any(vector):
            raise ValueError("Embedding vectors must be nonzero")


def validate_query_embedding(vectors: Sequence[Sequence[float]]) -> None:
    try:
        validate_embedding_batch(vectors, 1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Query embedding response must contain one nonzero vector of finite numeric values"
        ) from exc
