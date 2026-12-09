# Agentic RAG System — Tasks 1 to 5

A local, document-grounded question-answering system built from scratch (no LangChain, LangGraph, CrewAI, AutoGen or
LlamaIndex): knowledge base and retrieval, seven cooperating agents under a Supervisor, a Generator/Verifier pair with
citations, conversation memory, a six-screen Streamlit GUI, and an evaluation of Direct LLM vs Traditional RAG vs
Agentic RAG on 20 documents and 26 questions.

| Document | What it covers |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | architecture and workflow diagrams, modules, shared state, storage, configuration |
| [docs/EVALUATION.md](docs/EVALUATION.md) | dataset, the three systems, metrics, results, analysis, how to reproduce |
| [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | honest list of limitations |
| [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md) | test counts per task and what they do and do not show |
| [docs/REQUIREMENTS_TRACE.md](docs/REQUIREMENTS_TRACE.md) | requirement -> implementation -> evidence for Tasks 4, 5 and A-D |
| [reports/](reports/) | `Project_Report.pdf` and one explainer PDF per task (rebuild: `python docs/pdf/build_pdfs.py`) |
| [docs/screenshots/](docs/screenshots/) | the six GUI screens, captured from the running app |
| [TASK2_HANDOFF.md](TASK2_HANDOFF.md), [TASK3_HANDOFF.md](TASK3_HANDOFF.md), [TASK4_5_HANDOFF.md](TASK4_5_HANDOFF.md) | per-stage handoffs |

## Result in one paragraph

Full evaluation (26 questions, Qwen3-1.7B on a CPU): correctness Direct LLM 0.19, Traditional RAG 0.70, Agentic RAG 0.57.
Both RAG systems cite valid sources (1.00); Agentic RAG retrieved every expected document (recall 1.00 vs 0.87) but was
less correct than Traditional RAG, failed technically on 3 of 26 questions and was about 5.6x slower. With this small
model the extra orchestration did not pay for itself; details and causes are in `docs/EVALUATION.md`.

## Setup

```
python -m pip install -r requirements.txt
```

The first run downloads three pretrained models from the Hugging Face hub (embedder `all-MiniLM-L6-v2`, cross-encoder
reranker, and the chat model `Qwen/Qwen3-1.7B`, several GB in total, almost all of it the chat model); afterwards everything runs offline. A GPU is used
automatically if present; on a CPU a document question takes roughly one to two minutes through the full agentic
workflow (see the evaluation for measured latencies).

## Run the application

```
streamlit run app.py
```

Screens: **Knowledge Base** (upload PDF/TXT, index, inspect chunks, remove, rebuild), **Chat** (conversations with
memory, live agent progress), **Sources** (cited passages, which source supports which statement), **Agent Activity**
(timeline of every agent step, retrieval attempts, Supervisor decisions, counters, token usage), **Retrieval Settings**
(retrieval mode, top-k, rerank size, context budget, chunking) and **Evaluation** (run or load the three-system
comparison, examples, failed cases).

Environment variables: `KB_DATA_DIR` (storage, default `./data`), `KB_LLM` (`hf:<model id>`, default
`hf:Qwen/Qwen3-1.7B`), `KB_EMBEDDER` (`hash` for an offline test embedder, `multilingual`), `KB_EVAL_DIR`.

To try the evaluation corpus interactively, upload the files in `eval_data/corpus/` on the Knowledge Base screen.

## Run the evaluation

```
python run_evaluation.py                    # 26 questions x 3 systems, real models (about 70 minutes on a CPU)
python run_evaluation.py --per-category 1   # quick check
```

Writes `eval_results/latest.json` and `latest.md`. `eval_results/run1_baseline.*` is the first full run, kept for
transparency (run 2 followed generic robustness fixes made after reading run 1).

## Tests

```
python -m pytest -q
```

305 automated tests pass (`python -m pytest -q`, a few seconds). All tests are offline: they use a hashing embedder, scripted model doubles and, for the GUI, Streamlit's
headless `AppTest`. They establish that the code behaves as specified; they do not establish answer quality with a real
model — that is what the evaluation measures.

## Code map

| Area | Files |
|---|---|
| Knowledge base (Task 1) | `kb/`, `kb_screen.py` (stand-alone screen), `tests/test.py` |
| Retrieval and evidence (Task 2) | `retriever.py`, `reranker.py`, `grader.py` |
| Orchestration (Task 3) | `supervisor.py`, `shared_state.py`, `tool_registry.py`, `router.py`, `planner.py`, `query_rewriter.py`, `agent_base.py`, `llm_json.py` |
| Generation and verification (Task 4) | `generator.py`, `verifier.py`, `citations.py`, `memory.py`, `llm_backend.py` |
| GUI and backend (Task 5) | `app.py`, `gui_helpers.py`, `backend.py` |
| Evaluation | `evaluation.py`, `run_evaluation.py`, `eval_data/` |
| Diagrams | `docs/diagrams/make_diagrams.py` -> `architecture.svg`, `agent_workflow.svg` (`svg_to_png.js` for PNG) |
| Screenshots, PDFs | `docs/screenshots/capture_screenshots.js`, `docs/pdf/build_pdfs.py` |

Demos: `python demo_retrieval.py` (real embeddings and reranking), `python demo_orchestration.py` (conditional paths
with rule-based stand-ins, offline).

## Knowledge-base API (Task 1)

```python
from kb import KnowledgeBase
kb = KnowledgeBase("data")
kb.add_document(name, data)      # DocumentRecord with indexing status and error
kb.remove_document(doc_id); kb.list_documents(); kb.stats()
kb.update_chunking(size, overlap); kb.rebuild_index()
kb.get_chunks(); kb.get_chunk(chunk_id); kb.chunk_exists(chunk_id); kb.semantic_search(query, top_k)
```

Keep the same embedding model for indexing and retrieval; rebuild the index after changing the model or the chunking
(the GUI and `AppBackend.chat` do this automatically when the index is flagged out of date).
