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

**Model.** Sections 1-4: `Qwen/Qwen3-1.7B` (local, `transformers`, CPU, greedy decoding, thinking mode off), embedder
`all-MiniLM-L6-v2`, reranker `cross-encoder/ms-marco-MiniLM-L6-v2`. Section 5 repeats the evaluation with `claude-haiku-5-5`
through the Anthropic API (same embedder, reranker, prompts and code). One run per question and system.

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
python run_evaluation.py --llm anthropic:claude-haiku-5-5 --out eval_results/claude-haiku-5-5   # section 5; needs ANTHROPIC_API_KEY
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

**Correction (2026-12-10, after run 3).** The `claim_support` figures of runs 1-3 were computed with a claim splitter
that mishandled a citation written after the full stop ("... 21 days. [1]"; see section 5.4). For such answers the metric scored an
empty sentence instead of the real one. The fix is in the code (`split_claims`), the saved JSON files are left as they were, and
`python docs/rescore_claim_support.py` recomputes the metric offline from the saved answers:

| Run | System | saved | recomputed | records that change |
|---|---|---|---|---|
| Qwen3-1.7B (run 2) | Traditional RAG | 0.87 | 0.89 | q02, q07, q10, q14, q19 |
| Qwen3-1.7B (run 2) | Agentic RAG | 0.96 | 0.86 | q10, q24 |
| Claude Haiku 5.5 (run 3) | Traditional RAG | 0.98 | 0.98 | - |
| Claude Haiku 5.5 (run 3) | Agentic RAG | 0.97 | 0.97 | - |

So the statement in the analysis below that Agentic RAG had **higher claim support with Qwen is not supported**: with correct claim splitting it is slightly
lower (0.86 vs 0.89, a lexical proxy, 19 and 21 scored answers). Citation validity, correctness, retrieval recall and the Claude figures are not affected.
The corrected metric does score q10 at 0.0 for Qwen's two RAG systems, but not because it detects the wrong 5,000 EGP rate: it marks every derived figure
(26,250, 37,500) as unsupported, including the correct calculations of Qwen's Traditional RAG and of both Claude systems (their q10 stays at 0.5). It still cannot
tell a wrong rate from a correct calculation, and it penalises correct arithmetic. Only this one metric was recomputed; a full re-run would also let the Verifier see correctly split claims, and was not done.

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
  (the higher claim support first reported here, 0.96 vs 0.87, was an artifact of the claim splitter; see the correction under 4.1). It also won q13, a two-part question that needed the planner.
* **Shared failures:** q10, q11, q15 are wrong for both RAG systems (for q10 the 5,000 EGP graduate rate was used
  instead of 3,500 EGP; the Verifier passed it, and the lexical claim-support metric cannot see it). None of the three
  ambiguous questions was clarified by either RAG system (Direct LLM 0.33).
* **Caveats.** 26 questions, one run each: one question moves a category by 4-33 points and no significance claim is
  made. Scoring is rule-based and lenient toward long answers (e.g. the Direct LLM's q20 answer counts as a
  clarification because it says it lacks context). This section's result is for a 1.7B model; section 5 repeats the
  evaluation with a stronger model, and the ranking of the two RAG systems reversed.

## 5. Second model: Claude Haiku 5.5 (run 3)

Section 4 ends with the open question whether the architecture pays off with a more capable model. This section answers
it for one model, `claude-haiku-5-5` through the Anthropic Messages API, on the same 26 questions. The saved run is
`eval_results/claude-haiku-5-5/latest.json` (run date 2026-12-10 00:12:13, wall time 5.1 minutes,
against 73 minutes for Qwen3-1.7B on a CPU). The Qwen results were not touched. Only the fictional corpus text and the
questions were sent to the API.

```
export ANTHROPIC_API_KEY=...        # never committed or printed
python run_evaluation.py --llm anthropic:claude-haiku-5-5 --out eval_results/claude-haiku-5-5
python docs/compare_runs.py         # prints the tables below from the two JSON files
```

### 5.1 What is the same and what is different (read this before the numbers)

Same: the 20 documents, 26 questions, embedder, reranker, retrieval settings (hybrid, top-k 5, rerank 5, chunks 800/150,
context budget 6000), all agent prompts, all code, and the scoring rules. The only change is the LLM behind the shared `LLMClient`.

Differences that could affect the comparison:

* **Output budget.** `max_tokens` is 1024 for Claude, `max_new_tokens` was 400 for Qwen. Claude's answers and Verifier replies are longer
  (mean completion tokens per Traditional RAG question: 345 vs 72). I did not check per call whether any reply hit the limit.
* **Sampling.** Qwen ran with greedy decoding. The API **rejects `temperature`** for this model (HTTP 400, "Extra inputs are not permitted"),
  and the installed SDK has no such parameter, so none is sent: Claude runs with the API's default sampling and a rerun may give different
  answers. The run was **not repeated**, so run-to-run variation is unknown.
* **Prompts were written and tuned for the 1.7B model** (Router prompt on the 14-case check, repair prompts after run 1) and were **not changed** for Claude.
* **Latency is not comparable**: local CPU inference against a network API. The call and token counts are comparable.
* **Not a blind test.** The benchmark and the runs-1-and-2 failure analysis were known before this run; nothing was changed between them. One run per question and system, no significance claims.
* A 5-question smoke run (`--per-category 1`, written to a scratch directory, not kept) preceded the full run; it changed nothing.

### 5.2 Results

Columns A = `hf:Qwen/Qwen3-1.7B` (run 2), B = `anthropic:claude-haiku-5-5` (run 3).

| Metric | Direct LLM A | Traditional RAG A | Agentic RAG A | Direct LLM B | Traditional RAG B | Agentic RAG B |
|---|---|---|---|---|---|---|
| Correctness (mean) | 0.19 | 0.70 | 0.57 | 0.32 | 0.79 | 0.85 |
|    answerable | 0.00 | 1.00 | 1.00 | 0.11 | 1.00 | 0.89 |
|    multi_document | 0.17 | 0.61 | 0.39 | 0.22 | 0.83 | 1.00 |
|    follow_up | 0.25 | 0.62 | 0.38 | 0.25 | 0.62 | 0.75 |
|    ambiguous | 0.33 | 0.00 | 0.00 | 0.67 | 0.00 | 0.67 |
|    unanswerable | 0.50 | 0.75 | 0.50 | 0.75 | 1.00 | 0.75 |
| Citation validity | N/A | 1.00 | 1.00 | N/A | 1.00 | 1.00 |
| Claim support (lexical proxy) | N/A | 0.87 | 0.96 | N/A | 0.98 | 0.97 |
| Source precision | N/A | 0.74 | 0.79 | N/A | 0.92 | 0.97 |
| Retrieval recall | N/A | 0.87 | 1.00 | N/A | 0.87 | 1.00 |
| Failed runs (of 26) | 0 | 0 | 3 | 0 | 0 | 2 |
| Latency, mean s | 10.6 | 23.8 | 134.4 | 1.3 | 2.0 | 8.6 |
| LLM calls, mean | 1.0 | 1.0 | 6.1 | 1.0 | 1.0 | 4.8 |
| Agent calls, mean | 1.0 | 2.0 | 9.0 | 1.0 | 2.0 | 7.7 |
| Retrieval rounds, mean | 0.00 | 1.00 | 1.39 | 0.00 | 1.00 | 1.08 |
| Prompt tokens, mean | 73 | 1099 | 4626 | 97 | 1587 | 4797 |
| Completion tokens, mean | 48 | 72 | 467 | 129 | 345 | 1359 |

Questions answered fully correctly (all key facts, or the expected abstention / clarification), of 26:
Direct LLM 4 -> 7, Traditional RAG 16 -> 19, Agentic RAG 13 -> 22 (Qwen -> Claude).

The Evaluation screen of the GUI shows this run when started with `KB_EVAL_DIR=eval_results/claude-haiku-5-5`
(`docs/screenshots/07-evaluation-claude-haiku-5-5.png`, captured by `docs/screenshots/capture_evaluation.js`). Its sidebar still
reads "LLM: hf:Qwen/Qwen3-1.7B" because that line shows the model the app itself is configured with, not the one behind the loaded results; the
line under the title ("LLM anthropic:claude-haiku-5-5") is the one that belongs to the results.

Token and call totals over the whole run:

| System | prompt A | completion A | LLM calls A | prompt B | completion B | LLM calls B |
|---|---|---|---|---|---|---|
| Direct LLM | 1,904 | 1,248 | 26 | 2,513 | 3,357 | 26 |
| Traditional RAG | 28,579 | 1,874 | 26 | 41,274 | 8,961 | 26 |
| Agentic RAG | 120,272 | 12,151 | 158 | 124,730 | 35,341 | 126 |

Agentic RAG vs Traditional RAG, per question: with Qwen the agentic system was right and Traditional wrong on 1 question(s) (q13) and the reverse on 4 (q12, q14, q17, q26);
with Claude it was right where Traditional was wrong on 5 (q10, q13, q19, q20, q21) and the reverse on 2 (q03, q25); both right 17, both wrong 2 (q18, q22).

### 5.3 Per question (Y = correct)

| ID | Category | Qwen: Direct / Trad / Agentic | Claude: Direct / Trad / Agentic | Qwen agentic outcome | Claude agentic outcome |
|---|---|---|---|---|---|
| q01 | answerable | n / Y / Y | n / Y / Y | answered | answered |
| q02 | answerable | n / Y / Y | Y / Y / Y | answered | answered |
| q03 | answerable | n / Y / Y | n / Y / n | answered | failed / revision_limit |
| q04 | answerable | n / Y / Y | n / Y / Y | answered | answered |
| q05 | answerable | n / Y / Y | n / Y / Y | answered | answered |
| q06 | answerable | n / Y / Y | n / Y / Y | answered | answered |
| q07 | answerable | n / Y / Y | n / Y / Y | answered | answered |
| q08 | answerable | n / Y / Y | n / Y / Y | answered | answered |
| q09 | answerable | n / Y / Y | n / Y / Y | answered | answered |
| q10 | multi_document | n / n / n | n / n / Y | answered | answered |
| q11 | multi_document | n / n / n | n / Y / Y | answered | answered |
| q12 | multi_document | n / Y / n | n / Y / Y | insufficient_evidence / retrieval_limit | answered |
| q13 | multi_document | n / n / Y | n / n / Y | answered | answered |
| q14 | multi_document | n / Y / n | n / Y / Y | insufficient_evidence / retrieval_limit | answered |
| q15 | multi_document | n / n / n | n / Y / Y | answered | answered |
| q16 | follow_up | n / Y / Y | n / Y / Y | answered | answered |
| q17 | follow_up | Y / Y / n | Y / Y / Y | answered | answered |
| q18 | follow_up | n / n / n | n / n / n | failed / grader_failed | failed / revision_limit |
| q19 | follow_up | n / n / n | n / n / Y | answered | answered |
| q20 | ambiguous | Y / n / n | n / n / Y | answered | clarification_needed / needs_clarification |
| q21 | ambiguous | n / n / n | Y / n / Y | answered | clarification_needed / needs_clarification |
| q22 | ambiguous | n / n / n | Y / n / n | failed / verifier_failed | insufficient_evidence / retrieval_limit |
| q23 | unanswerable | Y / Y / Y | Y / Y / Y | insufficient_evidence / retrieval_limit | insufficient_evidence / retrieval_limit |
| q24 | unanswerable | Y / Y / Y | Y / Y / Y | answered | answered |
| q25 | unanswerable | n / n / n | n / Y / n | failed / grader_failed | answered |
| q26 | unanswerable | n / Y / n | Y / Y / Y | answered | insufficient_evidence / retrieval_limit |

### 5.4 Analysis

**Headline.** With Claude Haiku 5.5 the order of run 2 reversed: Agentic RAG 0.85 vs Traditional RAG 0.79 vs Direct LLM 0.32
(Qwen: 0.57 / 0.70 / 0.19). The agentic system gained 0.28 points from the better model,
Traditional RAG 0.09. But the lead over Traditional RAG is 0.06 in mean score, i.e.
3 questions in the strict count, from one run with default sampling on a 26-question, self-authored benchmark. It is a **consistent direction, not a demonstrated difference**.

**Where Agentic RAG wins, and why** (Claude):

* **q13** (two-part question): Traditional RAG's single retrieval missed the graduate-tuition document (retrieval recall 0.5) and it answered "the passages do not state the tuition amount"; the Planner's two sub-searches found both documents. A real orchestration effect.
* **q19** (follow-up "How much is the deposit for that?"): Traditional RAG does not see the chat history, retrieved the wrong topic (the acceptance deposit; recall 0.0); the agentic Query Rewriter resolved "that" to housing. A real orchestration effect.
* **q20, q21** (ambiguous): only the agentic system can ask a clarifying question; Traditional RAG has no such step by design, so it answered one of several possible readings. This is a capability of the architecture, but it is also what the scoring rewards in this category.
* **q10** (scholarship arithmetic): both systems computed the right amounts (52,500 and 26,250 EGP). Traditional RAG scored 0.5 because its answer never states the 3,500 EGP per-credit rate, which is one of the two reference key facts; the agentic answer states it. This one is mostly the strictness of the key-fact scorer.

**Where Agentic RAG loses.**

* **q03 and q18 are not model failures but a pipeline bug.** Claude often writes the citation after the full stop ("... 21 days. [1]"). `split_claims` (`kbai/agents/citations.py`) then
  splits that into a sentence without a citation and a second, empty "sentence" that holds only `[1]`. The Verifier reads "claim 1 cites no passages, claim 2 is empty", correctly asks for
  revision, the Generator repeats the same format, and the run ends as `failed / revision_limit` after the 2 allowed revisions. Both failed agentic runs of this run have this cause (checked: `split_claims('... 21 days. [1]', ...)` reproduces it offline).
  Traditional RAG has no Verifier, so the same format passes there (4 of its answers contain such an empty claim). Qwen's answers had the same shape in 5 agentic and 9 traditional records, and the Qwen Verifier passed all of those agentic answers (all ended as `answered / verified`); the stricter Claude Verifier is what exposed the splitter defect. **The bug was fixed afterwards** (`split_claims` now moves a marker written after the full stop in front of it; two regression tests, one of them through the real Generator and Verifier). **The saved run 3 predates the fix and was not repeated**, so whether q03 and q18 would turn correct is untested. The logs point that way: q03's generated answer has the same length (65 characters) as the correct answer Traditional RAG gave, and the Verifier's own reason for q18 quotes "renew twice unless reserved", i.e. the generated answer contained the reference fact.
* **q25** ("How can I try out for the university football team?"): the Router chose the general-knowledge route, so the agentic system answered from general knowledge (labelled "not from the uploaded documents") instead of abstaining; Traditional RAG retrieved, found nothing and abstained. The same mechanism as Qwen's q26 (dress code), on a different question.
* **q22** ("How long do I have to appeal?"): both systems wrong. The agentic system ran all 3 retrieval rounds, and its final "not enough evidence" message lists the different appeal deadlines it found, so it recognised the ambiguity but ended as an abstention, not a clarifying question.

**Other metrics.** Citation validity stays 1.00. Retrieval recall is unchanged (0.87 Traditional, 1.00 Agentic): retrieval does not depend on the model for Traditional RAG, and
the agentic reformulation already reached every expected document with Qwen. The lexical claim-support proxy is about equal (0.98 vs 0.97). The agentic advantage first reported for Qwen (0.96 vs 0.87) does not survive the splitter fix (0.86 vs 0.89, see the correction under 4.1).
Source precision is higher for Agentic RAG (0.97 vs 0.92).

**Direct LLM.** 0.32. The rule-based detector flags 21 of its 26 answers as an abstention or a request for context (Qwen: 12 of 26), because it tends to hedge ("this depends on your institution"); that is credited on the ambiguous and unanswerable questions and earns nothing on the answerable ones.
Two of its 7 correct answers (q02 "15 to 30 minutes", q17 "3.0") are generic guesses that happen to contain the reference key fact; the scorer cannot tell a guess from knowledge.

**Cost.** Agentic RAG used 4.8 model calls per question against 1.0, 160,071 prompt+completion tokens over the run against 50,235 (3.2x),
and 8.6 s per question against 2.0 s (4.4x; with Qwen 5.6x). The extra cost is real, so whether it pays depends on how often
questions need planning, rewriting or clarification. No monetary cost is computed here.

### 5.5 Do the earlier failure causes persist?

| Cause found with Qwen (section 4.4) | With Claude Haiku 5.5 | Verdict |
|---|---|---|
| Grader too strict: q12, q14 ended as "insufficient evidence" after 3 rounds although all documents were retrieved | q12 and q14: the Grader accepted the evidence in the first round and both were answered correctly. The retrieval limit was reached only on q22, q23, q26 (q23 and q26 are unanswerable, so abstaining is correct) | not reproduced with this model; may still occur with others |
| Ambiguous questions never clarified | Agentic RAG asked for clarification on q20 and q21, not on q22. Traditional RAG never does (no such step) | partly persists (1 of 3 missed; 2 of 3 handled) |
| Follow-up rewrite loses a qualifier (q17 "graduate") | the rewrite was "What CGPA does a graduate student need to stay out of academic probation?" and q17 was correct | not reproduced |
| Arithmetic / wrong rate (q10) | agentic used 3,500 EGP and got 26,250; Traditional's amounts were right too | not reproduced |
| Grader / Verifier JSON failures (q18, q22, q25 with Qwen) | no `grader_failed` or `verifier_failed` runs | not reproduced |
| General-knowledge route answers an institution question (Qwen q26) | same mechanism on q25 (football tryout); q26 now correct | persists |
| *new with Claude:* citation after the full stop breaks claim splitting (q03, q18) | the only 2 failed agentic runs | **pipeline bug; fixed in the code afterwards, run 3 predates the fix** |

### 5.6 Does Agentic RAG pay off with a capable model?

Qualified yes on this benchmark, with limits. With Claude Haiku 5.5 the agentic system had the highest correctness (0.85 vs 0.79) and its gains sit in the categories that need orchestration
(multi_document 1.00 vs 0.83, follow_up 0.75 vs 0.62, ambiguous 0.67 vs 0.00),
while it was behind on answerable (0.89 vs 1.00, the q03 bug) and unanswerable (0.75 vs 1.00, the q25 route). It costs about 4x the latency and 3x the tokens of Traditional RAG.
The reversal from Qwen supports the explanation given in section 4 (the small model's Grader, Router and JSON discipline were the bottleneck), but this run cannot separate "stronger model" from
run-to-run variation, and two of the four agentic misses come from a fixable pipeline defect rather than from the model or the design. A fair claim is: *the architecture did not pay off with a 1.7B model and did with Claude Haiku 5.5 on these 26 questions, by a margin of 3 questions that one
sample cannot establish.* Repeated runs, a rerun with the `split_claims` fix and a larger independent question set are the next steps.
