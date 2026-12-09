# Existing Code Audit (before Task 3 changes)

**Toolchain:** Python 3.13.18, pytest 9.1.1, numpy 2.5.3, pypdf. Not installed in this container:
`sentence-transformers`, `streamlit`, `torch` (needed only for real-model demos / GUI, not for Task 3 tests).
**Workspace:** `KBAI_project` (superset of `kb_project`; `diff -rq` shows `kb_project` lacks only the Task 2 files and has an older README). Not a Git repository.

## Architecture
- `kbai/kb/` (Task 1): `KnowledgeBase` — add/remove/list documents, chunking, embedding, persistent vector store, `semantic_search`, `get_chunks`, `chunk_exists`, `stats()` (incl. `needs_rebuild`).
- `kbai/retrieval/retriever.py`, `kbai/retrieval/reranker.py`, `kbai/retrieval/grader.py` (Task 2): duck-typed agents with `run(dict) -> dict`, `status` in `ok|error`.
- `examples/kb_screen.py`: Streamlit screen for Task 1 only.
- **Missing for Task 3:** shared state, BaseAgent, Supervisor, Router, Planner, Query Rewriter, tool registry, LLM-JSON validation, workflow tests. No Generator/Verifier/memory (Task 4), no full GUI (Task 5).

## Baseline (before edits)
`python3 -m pytest tests/test_kb.py tests/test_retriever.py tests/test_evidence.py -q` → **51 passed** (matches the handoff's count).
Tests use the hashing embedder and a scorer double; no real-model accuracy is established.

## Observations relevant to Task 3
- Agents already return `{'status': 'ok'|'error', ..., 'error': str|None}` and do not mutate input → Supervisor can treat any agent uniformly.
- `Retriever.run` handles one query per call; Supervisor must iterate subquestions and merge by `chunk_id`.
- `Retriever` rejects a stale index (`needs_rebuild`) with `status='error'` — Supervisor must report this as a **failure**, not "insufficient evidence".
- `Grader` is strict about JSON (single Markdown fence allowed, no prose) — new agents follow the same policy.
- `Reranker` guarantee of per-subquestion coverage is a heuristic; after a retry a previously accepted chunk can be pushed out by `rerank_top_n` → Supervisor re-adds previously accepted chunks (budget permitting) before re-grading.
- No defects found in Task 1/2 files within Task 3's scope; they are left unchanged.
