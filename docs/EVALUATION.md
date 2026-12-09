# Evaluation: Direct LLM vs Traditional RAG vs Agentic RAG

## 1. Setup

**Dataset** (`eval_data/`). 20 fictional university-handbook documents (`corpus/*.txt`, 1.8-2.2 KB each, 74 chunks at the
default 800/150 chunking) and 26 questions with reference answers (`questions.json`):

| Category | Count | Expected behaviour |
|---|---|---|
| answerable (single document) | 9 | answer with the reference facts |
| multi_document (needs two or more documents, some need arithmetic) | 6 | answer combining the documents |
| follow_up (carries a short chat history, the question alone is incomplete) | 4 | resolve the reference, then answer |
| ambiguous (too vague to answer) | 3 | ask a clarifying question |
| unanswerable (topic not in the documents) | 4 | say the documents do not contain it |

The documents are invented (a made-up "Nile Valley University"), so a model cannot know the answers from pre-training;
that is deliberate, it makes the Direct LLM baseline a fair "no retrieval" control. `python eval_data/check_dataset.py`
validates the files (required fields, category counts and behaviours, expected sources exist and contain the key facts, and the unanswerable topics have no keyword hits in the corpus).

**Systems** (`evaluation.py`). All three use the same `LLMClient` object (same model, same greedy decoding), the same
knowledge base and the same retrieval settings (hybrid, top-k 5, chunking 800/150):

| System | Pipeline |
|---|---|
| Direct LLM | one prompt: the question (plus the chat history as text); no documents |
| Traditional RAG | fixed pipeline: retrieve top-k with the configured mode -> the same Generator as the agentic system -> answer. No routing, planning, follow-up rewriting, reranking, evidence grading, verification or retries. A "needs more evidence" reply from the Generator is reported as an abstention. |
| Agentic RAG | the full Supervisor workflow (`docs/ARCHITECTURE.md`) |

Because Traditional RAG shares the Generator, differences between it and Agentic RAG come from the orchestration
(routing, planning, rewriting, reranking, grading, verification, retries), not from a different prompt.
Traditional RAG does not see the chat history (a fixed pipeline has no rewriting step), which is exactly what the
follow-up questions probe.

**Model.** `Qwen/Qwen3-1.7B` (local, `transformers`, CPU, greedy decoding, thinking mode off), embedder
`all-MiniLM-L6-v2`, reranker `cross-encoder/ms-marco-MiniLM-L6-v2`. One run per question and system.

## 2. Metrics (all deterministic; no model is used as a judge)

| Group | Metric | Definition |
|---|---|---|
| Correctness | `correctness` | answerable / multi-doc / follow-up: share of the reference key facts that appear in the answer (a failed run scores 0; a question is `correct` only if all are present). unanswerable: 1 if the system abstained. ambiguous: 1 if it asked a clarifying question. |
| Faithfulness | `citation_validity` | share of cited chunk ids that exist in the knowledge base (and, for Agentic RAG, were accepted evidence) |
| | `claim_support` | share of cited sentences whose figures and most content words occur in the cited text (a **lexical proxy**: it cannot tell that a number was taken from the wrong passage) |
| | `source_precision` | share of cited documents that are expected sources |
| | `retrieval_recall` | share of expected documents present in the evidence the system retrieved |
| Efficiency | latency, LLM calls, agent calls, retrieval rounds, prompt and completion tokens | measured per question |

Faithfulness metrics are N/A for Direct LLM (it has no citations) and for answers without citations; they are never
reported as 0 in those cases.

## 3. How to reproduce

```
python run_evaluation.py                 # all 26 questions x 3 systems (about an hour on a CPU)
python run_evaluation.py --per-category 1
```

Results are written to `eval_results/latest.json` (every answer, event log and metric) and `latest.md`. The
Evaluation screen of the GUI loads the same file and can also run a smaller sample.
