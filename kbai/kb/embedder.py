"""Embedding backends. All return L2-normalized float32 matrices (n, dim);
zero vectors are left as zeros (never NaN)."""
from __future__ import annotations

import hashlib
import re

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MULTILINGUAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 1:
        m = m[None, :]
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0           # zero vectors stay zero
    return (m / norms).astype(np.float32)


class SentenceTransformerEmbedder:
    """Pretrained model, inference only."""

    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._dim = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._dim = int(self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dim(self) -> int:
        self._load()
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._load()
        vecs = model.encode(list(texts), batch_size=self.batch_size,
                            convert_to_numpy=True, show_progress_bar=False)
        return l2_normalize(vecs)


class HashingEmbedder:
    """Dependency-free bag-of-words hashing embedder.
    ONLY for tests / offline demos - it is not a pretrained model."""

    def __init__(self, dim: int = 512):
        self.model_name = f"hashing-{dim}"
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"\w+", (t or "").lower()):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return l2_normalize(out) if len(texts) else out


def create_embedder(name: str | None = None):
    """name: None/'default' | 'multilingual' | 'hash' | any HF model id."""
    if name in (None, "", "default"):
        return SentenceTransformerEmbedder(DEFAULT_MODEL)
    if name == "multilingual":
        return SentenceTransformerEmbedder(MULTILINGUAL_MODEL)
    if name == "hash":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(name)
