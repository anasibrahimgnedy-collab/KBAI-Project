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
| [docs/screenshots/cases/](docs/screenshots/cases/README.md) | 53 screenshots of every GUI case (empty, success, error, live progress, edge cases), with an index and the small quirks they revealed |
| [docs/handoffs/TASK2_HANDOFF.md](docs/handoffs/TASK2_HANDOFF.md), [docs/handoffs/TASK3_HANDOFF.md](docs/handoffs/TASK3_HANDOFF.md), [docs/handoffs/TASK4_5_HANDOFF.md](docs/handoffs/TASK4_5_HANDOFF.md) | per-stage handoffs |

## Result in one paragraph

Full evaluation (26 questions, three systems, same model for all three).

| Model | Direct LLM | Traditional RAG | Agentic RAG | Agentic failed runs | Mean latency (Trad. / Agentic) |
|---|---|---|---|---|---|
| Qwen3-1.7B, local CPU (run 2) | 0.19 | 0.70 | 0.57 | 3 of 26 | 23.8 s / 134.4 s |
| Claude Haiku 5.5, Anthropic API (run 3, before the claim-splitting fix) | 0.32 | 0.79 | 0.85 | 2 of 26 | 2.0 s / 8.6 s |
| Claude Haiku 5.5, Anthropic API (run 4, after the fix) | 0.30 | 0.79 | 0.89 | 0 of 26 | 3.3 s / 8.6 s |

Both RAG systems cite valid sources (1.00 in both runs). With the 1.7B model the extra orchestration did not pay for itself:
Agentic RAG was less correct than Traditional RAG and about 5.6x slower. With Claude Haiku 5.5 the order reversed (agentic
right where Traditional was wrong on 5 questions, the reverse on 2 in run 3 and 1 in run 4), at about 3-4x the latency and 3x the tokens. One run per
question and no sampling control for Claude (the API rejects `temperature`), so the 0.06 lead is a direction, not a proven
difference. Both agentic failures in run 3 came from a claim-splitting bug; run 4 repeats the evaluation with the fix and has no failed runs (the
same bug had inflated Qwen's agentic claim-support figure, see the correction in `docs/EVALUATION.md` 4.1). Run 4 also shows sampling noise: one ambiguous
question flipped because the Router chose another route (`docs/EVALUATION.md` section 6). Details and causes: `docs/EVALUATION.md` sections 4 and 5; tables: `python docs/compare_runs.py`.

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
python run_evaluation.py --llm anthropic:claude-haiku-5-5 --out eval_results/claude-haiku-5-5   # Claude, about 5 minutes
python docs/compare_runs.py                 # tables comparing the Qwen run and the Claude run
```

Writes `eval_results/latest.json` and `latest.md`. `eval_results/run1_baseline.*` is the first full run, kept for
transparency (run 2 followed generic robustness fixes made after reading run 1).

## Tests

```
python -m pytest -q
```

309 automated tests pass (`python -m pytest -q`, a few seconds). All tests are offline: they use a hashing embedder, scripted model doubles and, for the GUI, Streamlit's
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
tests/                  309 offline tests (test_kb.py = Task 1 ... test_gui.py = Task 5)
eval_data/              20 documents, 26 questions, dataset checker
eval_results/           saved evaluation runs (latest = run 2, run1_baseline = run 1, claude-haiku-5-5/ = run 3, claude-haiku-5-5-fixed/ = run 4)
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
