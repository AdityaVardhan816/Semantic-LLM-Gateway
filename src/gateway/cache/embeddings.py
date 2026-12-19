from __future__ import annotations

import asyncio
import hashlib
import re
from typing import Protocol

import numpy as np

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "to",
        "of",
        "and",
        "or",
        "in",
        "on",
        "for",
        "with",
        "can",
        "you",
        "please",
        "me",
        "tell",
        "explain",
        "what",
        "how",
        "do",
        "does",
        "between",
        "about",
        "difference",
        "compare",
        "vs",
        "work",
        "works",
        "working",
        "prevent",
        "avoids",
        "avoid",
    }
)


class EmbeddingProvider(Protocol):
    """Protocol for text embedding backends returning L2-normalized vectors."""

    @property
    def dimension(self) -> int: ...

    async def embed(self, text: str) -> np.ndarray: ...


class HashNgramEmbedder:
    """Zero-dependency, deterministic subword + word feature-hashing embedder.

    Produces L2-normalized dense embeddings in <0.3 ms for fast offline CI,
    unit tests, and ultra-low-latency gateway benchmarks.
    """

    def __init__(self, dimension: int = 384) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def _hash_token(self, token: str, weight: float, vec: np.ndarray) -> None:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % self._dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def embed_sync(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        normalized = re.sub(r"[^a-z0-9\s]+", " ", text.lower()).strip()
        words = [w for w in normalized.split() if w]
        if not words:
            return vec

        content_words = [w for w in words if w not in _STOPWORDS] or words
        for w in content_words:
            # Word unigram + stemmed prefix for paraphrase overlap
            self._hash_token(f"w:{w}", 2.2, vec)
            if len(w) >= 5:
                self._hash_token(f"p:{w[:5]}", 1.2, vec)
            padded = f"^{w}$"
            for i in range(len(padded) - 2):
                self._hash_token(f"c3:{padded[i:i+3]}", 0.5, vec)

        for a, b in zip(content_words, content_words[1:], strict=False):
            self._hash_token(f"bg:{a}_{b}", 1.5, vec)

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    async def embed(self, text: str) -> np.ndarray:
        return self.embed_sync(text)


class FastEmbedder:
    """Production ONNX dense embedder backed by fastembed (e.g. BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = 384,
        max_workers: int = 2,
    ) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, threads=2)
        self._dim = dimension
        # Bounded pool avoids ONNX CPU thread oversubscription under high HTTP concurrency
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="onnx-emb")

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_sync(self, text: str) -> np.ndarray:
        raw = next(iter(self._model.embed([text])))
        vec: np.ndarray = np.asarray(raw, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    async def embed(self, text: str) -> np.ndarray:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._embed_sync, text)


def build_embedder(backend: str, model_name: str, dimension: int = 384) -> EmbeddingProvider:
    if backend == "fastembed":
        return FastEmbedder(model_name=model_name, dimension=dimension)
    return HashNgramEmbedder(dimension=dimension)
