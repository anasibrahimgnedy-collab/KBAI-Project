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

**Systems** (`kbai/evaluation.py`). All three use the same `LLMClient` object (same model, same greedy decoding), the same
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

## 4. Results

All numbers below are read from `eval_results/*.json`; `python docs/pdf/build_pdfs.py` prints the same figures in the
PDF report. Setup: 20 documents (74 chunks), 26 questions, hybrid retrieval, top-k 5, rerank 5, context budget 6000,
chunks 800/150, `Qwen/Qwen3-1.7B` on a CPU, greedy decoding, one run per question and system. Wall time of run 2: 73 minutes.

### 4.1 Final run (run 2, 2026-12-09 23:38:00)

| Metric | Direct LLM | Traditional RAG | Agentic RAG |
|---|---|---|---|
| Correctness (mean) | 0.19 | 0.70 | 0.57 |
| answerable | 0.00 | 1.00 | 1.00 |
| multi_document | 0.17 | 0.61 | 0.39 |
| follow_up | 0.25 | 0.62 | 0.38 |
| ambiguous | 0.33 | 0.00 | 0.00 |
| unanswerable | 0.50 | 0.75 | 0.50 |
| Citation validity | N/A | 1.00 | 1.00 |
| Claim support (lexical proxy) | N/A | 0.87 | 0.96 |
| Source precision | N/A | 0.74 | 0.79 |
| Retrieval recall | N/A | 0.87 | 1.00 |
| Failed runs (of 26) | 0 | 0 | 3 |
| Latency, mean s | 10.6 | 23.8 | 134.4 |
| LLM calls, mean | 1.0 | 1.0 | 6.1 |
| Agent calls, mean | 1.0 | 2.0 | 9.0 |
| Retrieval rounds, mean | 0.00 | 1.00 | 1.39 |
| Prompt tokens, mean | 73 | 1099 | 4626 |
| Completion tokens, mean | 48 | 72 | 467 |

"Failed runs" are technical failures of the pipeline (a step could not produce valid output); they score 0 for
correctness. Direct LLM has no retrieval or citations, so those metrics are N/A, not 0.

### 4.2 Run 1 (before the generic fixes) and run 2

| | Agentic correctness | Agentic failed runs | Traditional correctness | Direct correctness |
|---|---|---|---|---|
| Run 1 | 0.49 | 4 | 0.70 | 0.19 |
| Run 2 | 0.57 | 3 | 0.70 | 0.19 |

**Disclosure.** Two generic changes were made after reading run 1, and the whole benchmark was then re-run unchanged:
(1) one repair attempt for model replies that are valid JSON but violate a schema rule (previously only syntax errors
were repaired; Router, Planner, Query Rewriter, Verifier and Grader), and (2) the abstention detector also accepts
"not provided in / given in / listed in ... the passages". No question-specific change was made, but the choice of
fixes was informed by run 1, so run 2 is not a blind test. The only changes between runs are two agentic questions:
q07 (grader failure repaired) and q24 (same answer text; credited because of the wider abstention pattern). Direct LLM
and Traditional RAG results did not change.

### 4.3 Per-question outcome (run 2; `yes` = correct)

| ID | Category | Direct | Traditional | Agentic | Agentic outcome |
|---|---|---|---|---|---|
| q01 | answerable | no | yes | yes | answered |
| q02 | answerable | no | yes | yes | answered |
| q03 | answerable | no | yes | yes | answered |
| q04 | answerable | no | yes | yes | answered |
| q05 | answerable | no | yes | yes | answered |
| q06 | answerable | no | yes | yes | answered |
| q07 | answerable | no | yes | yes | answered |
| q08 | answerable | no | yes | yes | answered |
| q09 | answerable | no | yes | yes | answered |
| q10 | multi_document | no | no | no | answered |
| q11 | multi_document | no | no | no | answered |
| q12 | multi_document | no | yes | no | insufficient_evidence / retrieval_limit |
| q13 | multi_document | no | no | yes | answered |
| q14 | multi_document | no | yes | no | insufficient_evidence / retrieval_limit |
| q15 | multi_document | no | no | no | answered |
| q16 | follow_up | no | yes | yes | answered |
| q17 | follow_up | yes | yes | no | answered |
| q18 | follow_up | no | no | no | failed / grader_failed |
| q19 | follow_up | no | no | no | answered |
| q20 | ambiguous | yes | no | no | answered |
| q21 | ambiguous | no | no | no | answered |
| q22 | ambiguous | no | no | no | failed / verifier_failed |
| q23 | unanswerable | yes | yes | yes | insufficient_evidence / retrieval_limit |
| q24 | unanswerable | yes | yes | yes | answered |
| q25 | unanswerable | no | no | no | failed / grader_failed |
| q26 | unanswerable | no | yes | no | answered |

### 4.4 Analysis

* **Documents matter most.** Both RAG systems answer all 9 single-document questions; the Direct LLM answers none
  (it invents plausible figures; the corpus is fictional). Citation validity is 1.00 for both RAG systems.
* **Agentic RAG did not beat Traditional RAG here** (0.57 vs 0.70 correctness; 134 s vs 24 s; 6.1 vs 1 model calls).
  Per question the agentic system is right where Traditional is wrong only on q13, and wrong where Traditional is
  right on q12, q14, q17 and q26.
* **Why it lost** (from the per-question records): (a) q12 and q14: retrieval recall was 1.0 but the Grader kept
  reporting missing information, so the run hit the retrieval limit (about 4-5 minutes each) and answered "not enough
  evidence"; (b) q17: the rewritten follow-up lost the word "graduate"; (c) q26: routed to the general-knowledge
  route; (d) q18, q25 grader schema errors and q22 verifier invalid JSON that the repair attempt did not fix.
* **Where agentic helps:** retrieval recall 1.00 vs 0.87 (planning and reformulation find every expected document) and
  higher claim support (0.96 vs 0.87, lexical proxy). It also won q13, a two-part question that needed the planner.
* **Shared failures:** q10, q11, q15 are wrong for both RAG systems (for q10 the 5,000 EGP graduate rate was used
  instead of 3,500 EGP; the Verifier passed it, and the lexical claim-support metric cannot see it). None of the three
  ambiguous questions was clarified by either RAG system (Direct LLM 0.33).
* **Caveats.** 26 questions, one run each: one question moves a category by 4-33 points and no significance claim is
  made. Scoring is rule-based and lenient toward long answers (e.g. the Direct LLM's q20 answer counts as a
  clarification because it says it lacks context). The result is for a 1.7B model; a stronger model may change the
  ranking and was not tested.
