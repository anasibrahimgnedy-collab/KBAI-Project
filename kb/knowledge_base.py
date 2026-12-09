"""KnowledgeBase: the single entry point the other modules (Retriever, GUI,
Supervisor...) use. Handles upload, chunking, embedding, storage, removal,
rebuild and persistence.

Data layout (data_dir):
    documents.json      registry (name, status, #pages, #chunks, error...)
    settings.json       chunk_size / chunk_overlap
    raw/<doc_id>.ext    original uploaded file
    pages/<doc_id>.json normalized extracted pages (so rebuild needs no re-parsing)
    index/              vectors.npy + chunks.json + index_meta.json
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

from .chunking import chunk_pages, validate_chunk_params
from .embedder import create_embedder
from .ingestion import (DuplicateDocumentError, IngestionError, KBError,
                        extract_pages)
from .vector_store import VectorStore

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


@dataclass
class DocumentRecord:
    doc_id: str
    name: str
    file_type: str
    size_bytes: int
    status: str                 # "indexed" | "failed"
    num_pages: int = 0
    num_chunks: int = 0
    error: str | None = None
    added_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class KnowledgeBase:
    def __init__(self, data_dir: str | Path = "data", embedder=None,
                 chunk_size: int | None = None, chunk_overlap: int | None = None):
        self.data_dir = Path(data_dir)
        for sub in ("raw", "pages", "index"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.embedder = embedder or create_embedder()
        self.store = VectorStore(self.data_dir / "index")
        self._docs: dict[str, DocumentRecord] = {}

        saved = self._read_json(self.data_dir / "settings.json", {})
        self.chunk_size = chunk_size or saved.get("chunk_size", DEFAULT_CHUNK_SIZE)
        self.chunk_overlap = (chunk_overlap if chunk_overlap is not None
                              else saved.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP))
        validate_chunk_params(self.chunk_size, self.chunk_overlap)
        self.needs_rebuild = False
        self._load()

    # ------------------------------------------------------------ persistence
    @staticmethod
    def _read_json(path: Path, default):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return default

    def _load(self) -> None:
        for d in self._read_json(self.data_dir / "documents.json", []):
            rec = DocumentRecord(**d)
            self._docs[rec.doc_id] = rec
        try:
            self.store.load()
        except Exception:                       # corrupted index -> rebuild from pages
            self.store.clear()
            self.needs_rebuild = bool(self._docs)
        meta = self._read_json(self.data_dir / "index" / "index_meta.json", {})
        if meta and meta.get("embedding_model") != self.embedder.model_name:
            self.needs_rebuild = True           # index built with another model
        if meta and (meta.get("chunk_size"), meta.get("chunk_overlap")) != \
                (self.chunk_size, self.chunk_overlap):
            self.needs_rebuild = True

    def _save(self) -> None:
        with self._lock:
            self.store.save()
            _write_json(self.data_dir / "index" / "index_meta.json", {
                "embedding_model": self.embedder.model_name,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "num_chunks": len(self.store),
            })
            _write_json(self.data_dir / "documents.json",
                        [r.to_dict() for r in self._docs.values()])
            _write_json(self.data_dir / "settings.json", {
                "chunk_size": self.chunk_size, "chunk_overlap": self.chunk_overlap})

    # ------------------------------------------------------------ chunk build
    def _build_chunks(self, rec_id: str, name: str, pages) -> list[dict]:
        out = []
        for c in chunk_pages(pages, self.chunk_size, self.chunk_overlap):
            out.append({
                "chunk_id": f"{rec_id}_c{c.chunk_index:04d}",
                "doc_id": rec_id,
                "doc_name": name,
                "chunk_index": c.chunk_index,
                "page": c.page,
                "pages": c.pages,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "text": c.text,
            })
        return out

    # ------------------------------------------------------------ documents
    def add_document(self, filename: str, data: bytes) -> DocumentRecord:
        """Ingest + chunk + embed + store. Never raises for a bad *file*:
        it returns a record with status='failed' and `error` (for the GUI).
        Raises DuplicateDocumentError if the same content is already indexed."""
        with self._lock:
            name = Path(filename).name
            ext = Path(name).suffix.lower()
            doc_id = "doc_" + hashlib.sha1(data).hexdigest()[:10]
            existing = self._docs.get(doc_id)
            if existing and existing.status == "indexed":
                raise DuplicateDocumentError(
                    f"'{name}' is already indexed as '{existing.name}'.")
            try:
                pages = extract_pages(name, data)
                chunks = self._build_chunks(doc_id, name, pages)
                if not chunks:
                    raise IngestionError("The file produced no text chunks.")
                vectors = self.embedder.embed([c["text"] for c in chunks])

                (self.data_dir / "raw" / f"{doc_id}{ext}").write_bytes(data)
                _write_json(self.data_dir / "pages" / f"{doc_id}.json",
                            [{"page": p, "text": t} for p, t in pages])
                self.store.remove_document(doc_id)
                self.store.add(chunks, vectors)
                rec = DocumentRecord(doc_id, name, ext.lstrip("."), len(data),
                                     "indexed", num_pages=len(pages),
                                     num_chunks=len(chunks))
            except Exception as e:             # KBError or unexpected (e.g. model error)
                rec = DocumentRecord(doc_id, name, ext.lstrip("."), len(data),
                                     "failed", error=str(e))
            self._docs[doc_id] = rec
            self._save()
            return rec

    def add_file(self, path: str | Path) -> DocumentRecord:
        p = Path(path)
        return self.add_document(p.name, p.read_bytes())

    def remove_document(self, doc_id: str) -> int:
        """Delete document + all its chunks/vectors. Returns #chunks removed."""
        with self._lock:
            if doc_id not in self._docs:
                raise KBError(f"Unknown document id: {doc_id}")
            removed = self.store.remove_document(doc_id)
            rec = self._docs.pop(doc_id)
            for f in (self.data_dir / "raw").glob(f"{doc_id}.*"):
                f.unlink(missing_ok=True)
            (self.data_dir / "pages" / f"{doc_id}.json").unlink(missing_ok=True)
            self._save()
            return removed

    def list_documents(self) -> list[DocumentRecord]:
        return sorted(self._docs.values(), key=lambda r: r.added_at)

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        return self._docs.get(doc_id)

    def stats(self) -> dict:
        ok = [d for d in self._docs.values() if d.status == "indexed"]
        return {"documents": len(self._docs), "indexed_documents": len(ok),
                "failed_documents": len(self._docs) - len(ok),
                "chunks": len(self.store),
                "embedding_model": self.embedder.model_name,
                "chunk_size": self.chunk_size, "chunk_overlap": self.chunk_overlap,
                "needs_rebuild": self.needs_rebuild}

    # ------------------------------------------------------------ settings / rebuild
    def update_chunking(self, chunk_size: int, chunk_overlap: int,
                        rebuild: bool = True) -> None:
        """Validate and apply new chunk settings; rebuild index when they change."""
        validate_chunk_params(chunk_size, chunk_overlap)
        with self._lock:
            changed = (chunk_size, chunk_overlap) != (self.chunk_size, self.chunk_overlap)
            self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
            if changed:
                self.needs_rebuild = True
            if rebuild and (changed or self.needs_rebuild):
                self.rebuild_index()
            else:
                self._save()

    def rebuild_index(self, progress=None) -> dict:
        """Re-chunk and re-embed every stored document from its saved pages."""
        with self._lock:
            new_store = VectorStore(self.data_dir / "index")
            new_store.clear()
            docs = [d for d in self.list_documents() if d.status == "indexed"]
            for i, rec in enumerate(docs):
                raw = self._read_json(self.data_dir / "pages" / f"{rec.doc_id}.json", None)
                if raw is None:
                    rec.status, rec.error, rec.num_chunks = "failed", "Stored text missing.", 0
                    continue
                pages = [(p["page"], p["text"]) for p in raw]
                chunks = self._build_chunks(rec.doc_id, rec.name, pages)
                if chunks:
                    new_store.add(chunks, self.embedder.embed([c["text"] for c in chunks]))
                rec.num_chunks = len(chunks)
                if progress:
                    progress(i + 1, len(docs), rec.name)
            self.store = new_store
            self.needs_rebuild = False
            self._save()
            return self.stats()

    # ------------------------------------------------------------ access for other agents
    def get_chunks(self, doc_id: str | None = None) -> list[dict]:
        """All chunk dicts (text + metadata) - e.g. for the BM25/TF-IDF retriever."""
        return [c for c in self.store.items if doc_id is None or c["doc_id"] == doc_id]

    def get_chunk(self, chunk_id: str) -> dict | None:
        for c in self.store.items:
            if c["chunk_id"] == chunk_id:
                return c
        return None

    def chunk_exists(self, chunk_id: str) -> bool:
        return self.get_chunk(chunk_id) is not None

    def semantic_search(self, query: str, top_k: int = 5) -> list[dict]:
        """Basic cosine top-K, returns chunk dicts + 'score'. Handles empty input."""
        if not query or not query.strip() or not len(self.store):
            return []
        qv = self.embedder.embed([query])
        return [{**item, "score": score} for item, score in self.store.search(qv[0], top_k)]
