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
| [docs/handoffs/TASK2_HANDOFF.md](docs/handoffs/TASK2_HANDOFF.md), [docs/handoffs/TASK3_HANDOFF.md](docs/handoffs/TASK3_HANDOFF.md), [docs/handoffs/TASK4_5_HANDOFF.md](docs/handoffs/TASK4_5_HANDOFF.md) | per-stage handoffs |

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
`hf:Qwen/Qwen3-1.7B`; or `anthropic:<model id>`, see below), `KB_EMBEDDER` (`hash` for an offline test embedder, `multilingual`), `KB_EVAL_DIR`.

**Optional: Claude instead of the local model.** `KB_LLM=anthropic:claude-haiku-5-5` (or `--llm anthropic:claude-haiku-5-5`
for the evaluation) sends every prompt to the Anthropic Messages API. It needs `pip install anthropic` and an
`ANTHROPIC_API_KEY` environment variable; the key is never stored by the project. Everything the agents see (document
passages, questions) leaves the machine, so use it only with documents you may share. No `temperature` is sent (the
API rejects it for this model), so the Claude runs use the API's default sampling.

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

## Project layout

```
app.py                  Streamlit entry point:  streamlit run app.py
run_evaluation.py       evaluation entry point: python run_evaluation.py
kbai/                   the application package
  kb/                   Task 1  knowledge base: ingestion, chunking, embeddings, local vector store
  retrieval/            Task 2  retriever, reranker, evidence grader
  orchestration/        Task 3  supervisor, shared state, tool registry
  agents/               Tasks 3-4  agent base, router, planner, query rewriter, generator, verifier, citations
  llm/                  local chat model client, strict JSON parsing
  service/              backend facade used by the GUI (AppBackend) and conversation memory
  gui/                  helpers for the Streamlit screens
  evaluation.py         Task 5  three-system evaluation and scoring
tests/                  305 offline tests (test_kb.py = Task 1 ... test_gui.py = Task 5)
eval_data/              20 documents, 26 questions, dataset checker
eval_results/           saved evaluation runs (latest = run 2, run1_baseline = run 1)
examples/               runnable demos and the stand-alone Task 1 screen
docs/                   architecture, evaluation, limitations, tests, requirements trace,
                        handoffs/, task3/ (stage records), diagrams/, screenshots/, pdf/ (PDF builder)
reports/                Project_Report.pdf and one explainer PDF per task
```

Import from the package, for example `from kbai.kb import KnowledgeBase` or
`from kbai.orchestration.supervisor import build_supervisor`. Run commands from the repository root.

Demos: `python -m examples.demo_retrieval` (real embeddings and reranking), `python -m examples.demo_orchestration` (conditional paths
with rule-based stand-ins, offline).

## Knowledge-base API (Task 1)

```python
from kbai.kb import KnowledgeBase
kb = KnowledgeBase("data")
kb.add_document(name, data)      # DocumentRecord with indexing status and error
kb.remove_document(doc_id); kb.list_documents(); kb.stats()
kb.update_chunking(size, overlap); kb.rebuild_index()
kb.get_chunks(); kb.get_chunk(chunk_id); kb.chunk_exists(chunk_id); kb.semantic_search(query, top_k)
```

Keep the same embedding model for indexing and retrieval; rebuild the index after changing the model or the chunking
(the GUI and `AppBackend.chat` do this automatically when the index is flagged out of date).
