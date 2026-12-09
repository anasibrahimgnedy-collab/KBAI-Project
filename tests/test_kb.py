import io
import pytest

from kbai.kb import KnowledgeBase, create_embedder, DuplicateDocumentError
from kbai.kb.chunking import chunk_pages
from kbai.kb.ingestion import normalize_text, extract_pages, IngestionError

LONG = ("The university requires students to complete 120 credit hours. " * 30 +
        "\n\nAttendance below 75 percent leads to a failing grade. " * 20)


@pytest.fixture
def kb(tmp_path):
    return KnowledgeBase(tmp_path / "data", embedder=create_embedder("hash"),
                         chunk_size=300, chunk_overlap=60)


def test_normalize():
    assert normalize_text("a   b\t c\r\nd\n\n\n\ne  ") == "a b c d\ne"
    assert normalize_text("exam-\nination") == "examination"
    assert normalize_text("") == ""


def test_chunk_overlap_and_pages():
    pages = [(1, "Alpha beta gamma. " * 40), (2, "Delta epsilon zeta. " * 40)]
    chunks = chunk_pages(pages, 200, 50)
    assert len(chunks) > 3
    assert chunks[0].page == 1 and chunks[-1].page == 2
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[1].char_start < chunks[0].char_end        # overlap
    assert chunks[-1].char_end == len("\n".join(t.strip() for _, t in pages))


def test_invalid_params():
    with pytest.raises(ValueError):
        chunk_pages([(None, "x" * 500)], 200, 200)


def test_add_search_remove_reload(kb, tmp_path):
    r1 = kb.add_document("rules.txt", LONG.encode())
    r2 = kb.add_document("cooking.txt", ("Boil pasta in salted water. " * 40).encode())
    assert r1.status == r2.status == "indexed"
    assert kb.stats()["chunks"] == r1.num_chunks + r2.num_chunks

    top = kb.semantic_search("attendance failing grade", 3)
    assert top and top[0]["doc_name"] == "rules.txt"
    assert top[0]["chunk_id"].startswith(r1.doc_id)

    with pytest.raises(DuplicateDocumentError):
        kb.add_document("copy.txt", LONG.encode())

    # reload from disk
    kb2 = KnowledgeBase(tmp_path / "data", embedder=create_embedder("hash"))
    assert kb2.stats()["chunks"] == kb.stats()["chunks"]
    assert len(kb2.list_documents()) == 2
    assert not kb2.needs_rebuild

    # remove
    n = kb2.remove_document(r1.doc_id)
    assert n == r1.num_chunks
    assert all(c["doc_id"] != r1.doc_id for c in kb2.get_chunks())
    assert kb2.semantic_search("attendance", 3)[0]["doc_name"] == "cooking.txt"


def test_invalid_files(kb):
    assert kb.add_document("empty.txt", b"").status == "failed"
    assert kb.add_document("blank.txt", b"   \n\n  ").status == "failed"
    assert kb.add_document("x.docx", b"abc").status == "failed"
    bad = kb.add_document("bad.pdf", b"not a pdf")
    assert bad.status == "failed" and "PDF" in bad.error
    assert kb.stats()["chunks"] == 0
    assert kb.semantic_search("", 3) == [] and kb.semantic_search("q", 3) == []


def test_rebuild_after_chunk_change(kb):
    kb.add_document("rules.txt", LONG.encode())
    before = kb.stats()["chunks"]
    kb.update_chunking(600, 100)
    assert kb.stats()["chunks"] < before
    assert not kb.needs_rebuild
    with pytest.raises(ValueError):
        kb.update_chunking(100, 500)


def test_pdf_pages(kb):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 750, "Page one talks about library opening hours.")
    c.showPage()
    c.drawString(72, 750, "Page two talks about tuition payment deadlines.")
    c.save()
    rec = kb.add_document("handbook.pdf", buf.getvalue())
    assert rec.status == "indexed" and rec.num_pages == 2
    pages = {p for c in kb.get_chunks() for p in c["pages"]}
    assert pages == {1, 2}
