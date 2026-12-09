"""Document ingestion: read PDF/TXT bytes -> normalized pages.

Output of extract_pages(): list of (page_number | None, normalized_text).
TXT files have a single "page" whose number is None.
"""
from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


class KBError(Exception):
    """Base class for all knowledge-base errors."""


class IngestionError(KBError):
    """File is invalid, empty, unsupported or unreadable."""


class DuplicateDocumentError(KBError):
    """The same file content is already indexed."""


def normalize_text(text: str) -> str:
    """Normalize whitespace.

    - Unicode NFKC, remove NUL / control chars
    - join words hyphenated across line breaks ("exam-\\nination")
    - single newlines inside a paragraph become spaces
    - blank lines mark paragraph boundaries and are kept as a single "\\n"
    - runs of spaces/tabs collapse to one space
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", " ")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned = []
    for p in paragraphs:
        p = re.sub(r"\s+", " ", p).strip()
        if p:
            cleaned.append(p)
    return "\n".join(cleaned)


def _decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1256", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise IngestionError("Could not decode the text file (unknown encoding).")


def _extract_pdf(data: bytes) -> list[tuple[int | None, str]]:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise IngestionError("pypdf is not installed (pip install pypdf).") from e
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            if not reader.decrypt(""):
                raise IngestionError("PDF is password-protected.")
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception:
                raw = ""
            pages.append((i, normalize_text(raw)))
    except IngestionError:
        raise
    except Exception as e:
        raise IngestionError(f"Invalid or corrupted PDF: {e}") from e
    return pages


def extract_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file type '{ext or 'none'}'. Only PDF and TXT are supported.")
    if not data:
        raise IngestionError("The file is empty (0 bytes).")

    if ext == ".pdf":
        pages = _extract_pdf(data)
    else:
        pages = [(None, normalize_text(_decode_text(data)))]

    if not any(text.strip() for _, text in pages):
        hint = " (it may be a scanned PDF that needs OCR)" if ext == ".pdf" else ""
        raise IngestionError(f"No extractable text found in the file{hint}.")
    return pages
