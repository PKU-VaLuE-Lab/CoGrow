"""Small deterministic frozen text embeddings for reward-machine states."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence

import numpy as np


EMBEDDING_METHOD = "hashed_bag_of_words_v1"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def frozen_text_embedding(text: str, dimension: int) -> list[float]:
    """Return a deterministic, non-trainable signed hashing text vector."""

    if dimension <= 0:
        raise ValueError("embedding dimension must be positive")
    tokens = _TOKEN_RE.findall(text.lower())
    features = [*tokens, *(f"{left}_{right}" for left, right in zip(tokens, tokens[1:]))]
    vector = np.zeros(dimension, dtype=np.float32)
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % dimension
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector.tolist()


def freeze_state_embeddings(
    task_description: str,
    states: Sequence[Mapping[str, Any]],
    dimension: int,
) -> dict[str, Any]:
    """Embed each state goal once; the resulting vectors are checkpoint-external."""

    return {
        "method": EMBEDDING_METHOD,
        "dimension": int(dimension),
        "vectors": {
            str(state["id"]): frozen_text_embedding(
                f"{task_description}\n{state['goal']}", dimension
            )
            for state in states
        },
    }


def state_embedding_matrix(machine: Mapping[str, Any]) -> tuple[tuple[float, ...], ...]:
    """Return state vectors in machine order after checking the frozen payload."""

    embedding = machine.get("frozen_text_embedding")
    if not isinstance(embedding, Mapping):
        raise ValueError("machine has no frozen_text_embedding")
    if embedding.get("method") != EMBEDDING_METHOD:
        raise ValueError(f"unsupported embedding method: {embedding.get('method')}")
    dimension = int(embedding.get("dimension", 0))
    vectors = embedding.get("vectors")
    if dimension <= 0 or not isinstance(vectors, Mapping):
        raise ValueError("malformed frozen_text_embedding")
    matrix = []
    for state in machine["states"]:
        vector = vectors.get(str(state["id"]))
        if not isinstance(vector, list) or len(vector) != dimension:
            raise ValueError(f"invalid frozen embedding for state {state['id']}")
        matrix.append(tuple(float(value) for value in vector))
    return tuple(matrix)
