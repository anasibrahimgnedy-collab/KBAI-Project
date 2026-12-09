"""Local vector store: NumPy matrix + JSON metadata. Manual cosine similarity."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .embedder import l2_normalize


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class VectorStore:
    VECTORS_FILE = "vectors.npy"
    CHUNKS_FILE = "chunks.json"

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.items: list[dict] = []          # one dict per vector (text + metadata)

    def __len__(self) -> int:
        return len(self.items)

    # ---------- mutation ----------
    def add(self, items: list[dict], vectors: np.ndarray) -> None:
        if len(items) != len(vectors):
            raise ValueError("items and vectors must have the same length.")
        if not items:
            return
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(self.items) == 0:
            self.vectors = vectors.copy()
        else:
            if vectors.shape[1] != self.vectors.shape[1]:
                raise ValueError("Embedding dimension mismatch - rebuild the index.")
            self.vectors = np.vstack([self.vectors, vectors])
        self.items.extend(items)

    def remove_document(self, doc_id: str) -> int:
        keep = [i for i, it in enumerate(self.items) if it["doc_id"] != doc_id]
        removed = len(self.items) - len(keep)
        if removed:
            self.vectors = self.vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
            self.items = [self.items[i] for i in keep]
        return removed

    def clear(self) -> None:
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.items = []

    # ---------- search ----------
    def search(self, query_vec: np.ndarray, top_k: int = 5,
               doc_ids: set[str] | None = None) -> list[tuple[dict, float]]:
        """Cosine similarity (vectors are normalized -> dot product)."""
        if top_k <= 0 or not self.items:
            return []
        q = l2_normalize(np.asarray(query_vec, dtype=np.float32))[0]
        if not np.any(q):                      # zero query vector
            return []
        scores = self.vectors @ q
        if doc_ids is not None:
            mask = np.array([it["doc_id"] in doc_ids for it in self.items])
            scores = np.where(mask, scores, -np.inf)
        k = min(top_k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.items[i], float(scores[i])) for i in idx if np.isfinite(scores[i])]

    # ---------- persistence ----------
    def save(self) -> None:
        tmp_vec = self.dir / "vectors.tmp.npy"
        np.save(tmp_vec, self.vectors)
        os.replace(tmp_vec, self.dir / self.VECTORS_FILE)
        _atomic_write_text(self.dir / self.CHUNKS_FILE,
                           json.dumps(self.items, ensure_ascii=False))

    def load(self) -> bool:
        vp, cp = self.dir / self.VECTORS_FILE, self.dir / self.CHUNKS_FILE
        if not (vp.exists() and cp.exists()):
            return False
        vectors = np.load(vp)
        items = json.loads(cp.read_text(encoding="utf-8"))
        if len(items) != len(vectors):
            raise ValueError("Corrupted index: vectors/metadata size mismatch.")
        self.vectors, self.items = vectors.astype(np.float32), items
        return True
