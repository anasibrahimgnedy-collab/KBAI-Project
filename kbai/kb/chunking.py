"""Overlapping character-based chunking that respects sentence/word boundaries
and keeps page numbers."""
from __future__ import annotations

from dataclasses import dataclass

_SENTENCE_ENDS = (". ", "! ", "? ", "؟ ", "。", "\n")
MIN_CHUNK_SIZE = 100


@dataclass
class Chunk:
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    page: int | None          # first page the chunk touches (None for TXT)
    pages: list[int]          # all pages the chunk touches


def validate_chunk_params(chunk_size: int, overlap: int) -> None:
    if not isinstance(chunk_size, int) or not isinstance(overlap, int):
        raise ValueError("chunk_size and overlap must be integers.")
    if chunk_size < MIN_CHUNK_SIZE:
        raise ValueError(f"chunk_size must be >= {MIN_CHUNK_SIZE}.")
    if overlap < 0:
        raise ValueError("overlap must be >= 0.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")


def _find_break(text: str, start: int, end: int, size: int) -> int:
    """Pick a nice cut point in (start+size/2, end]: sentence end, else space."""
    lo = start + size // 2
    window = text[lo:end]
    best = -1
    for marker in _SENTENCE_ENDS:
        idx = window.rfind(marker)
        if idx != -1:
            best = max(best, lo + idx + len(marker))
    if best != -1:
        return best
    idx = window.rfind(" ")
    if idx != -1:
        return lo + idx + 1
    return end


def chunk_pages(pages: list[tuple[int | None, str]],
                chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    validate_chunk_params(chunk_size, overlap)

    full = ""
    spans: list[tuple[int, int, int | None]] = []   # (start, end, page)
    for page, text in pages:
        text = (text or "").strip()
        if not text:
            continue
        if full:
            full += "\n"
        s = len(full)
        full += text
        spans.append((s, len(full), page))

    n = len(full)
    chunks: list[Chunk] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            end = _find_break(full, start, end, chunk_size)
        piece = full[start:end].strip()
        if piece:
            touched = [p for (s, e, p) in spans if s < end and e > start and p is not None]
            chunks.append(Chunk(
                chunk_index=len(chunks), text=piece,
                char_start=start, char_end=end,
                page=touched[0] if touched else None,
                pages=sorted(set(touched))))
        if end >= n:
            break
        nxt = end - overlap
        if nxt <= start:
            nxt = end
        while 0 < nxt < end and not full[nxt - 1].isspace():   # don't start mid-word
            nxt += 1
        start = nxt
    return chunks
