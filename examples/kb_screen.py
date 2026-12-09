"""Screen 1 - Knowledge Base (Streamlit). Import render_knowledge_base_screen(kb)
into the team's main app, or run this file directly:  streamlit run examples/kb_screen.py
"""
import os

import pandas as pd
import streamlit as st

import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # run from anywhere: make `kbai` importable
from kbai.kb import KnowledgeBase, DuplicateDocumentError, KBError, create_embedder


@st.cache_resource
def get_kb() -> KnowledgeBase:
    # KB_EMBEDDER=hash -> offline test embedder; 'multilingual' for Arabic docs
    return KnowledgeBase("data", embedder=create_embedder(os.getenv("KB_EMBEDDER")))


def render_knowledge_base_screen(kb: KnowledgeBase) -> None:
    st.header("Knowledge Base")

    # --- metrics
    s = kb.stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", s["documents"])
    c2.metric("Chunks", s["chunks"])
    c3.metric("Embedding model", s["embedding_model"].split("/")[-1])
    if s["needs_rebuild"]:
        st.warning("The index is out of date (settings/model changed). Click 'Rebuild index'.")

    # --- upload
    st.subheader("Upload documents")
    files = st.file_uploader("PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    if files and st.button("Index uploaded files", type="primary"):
        bar = st.progress(0.0)
        for i, f in enumerate(files, start=1):
            try:
                rec = kb.add_document(f.name, f.getvalue())
                if rec.status == "indexed":
                    st.success(f"{rec.name}: {rec.num_chunks} chunks indexed.")
                else:
                    st.error(f"{rec.name}: {rec.error}")
            except DuplicateDocumentError as e:
                st.info(str(e))
            except KBError as e:
                st.error(str(e))
            bar.progress(i / len(files))

    # --- document list
    st.subheader("Documents")
    docs = kb.list_documents()
    if not docs:
        st.info("No documents yet. Upload some files above.")
    else:
        st.dataframe(pd.DataFrame([{
            "ID": d.doc_id, "Name": d.name, "Type": d.file_type,
            "Pages": d.num_pages, "Chunks": d.num_chunks,
            "Status": d.status, "Error": d.error or ""} for d in docs]),
            use_container_width=True, hide_index=True)

        col_a, col_b = st.columns([3, 1])
        target = col_a.selectbox("Select a document", [d.doc_id for d in docs],
                                 format_func=lambda i: f"{kb.get_document(i).name} ({i})")
        if col_b.button("Remove document"):
            n = kb.remove_document(target)
            st.success(f"Removed document and {n} chunks. Refresh to update the list.")
            st.rerun()

        with st.expander("Inspect chunks of the selected document"):
            for c in kb.get_chunks(target)[:50]:
                st.markdown(f"**{c['chunk_id']}** - page: {c['page'] or 'n/a'}")
                st.caption(c["text"])

    # --- chunking settings + rebuild
    st.subheader("Index")
    with st.form("chunk_form"):
        size = st.number_input("Chunk size (characters)", 100, 10000, kb.chunk_size, 50)
        overlap = st.number_input("Chunk overlap (characters)", 0, 5000, kb.chunk_overlap, 10)
        if st.form_submit_button("Apply & rebuild"):
            try:
                with st.spinner("Rebuilding index..."):
                    kb.update_chunking(int(size), int(overlap))
                st.success("Index rebuilt.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    if st.button("Rebuild index"):
        with st.spinner("Rebuilding index..."):
            kb.rebuild_index()
        st.success("Index rebuilt.")
        st.rerun()


if __name__ == "__main__":
    st.set_page_config(page_title="Knowledge Base", layout="wide")
    render_knowledge_base_screen(get_kb())
