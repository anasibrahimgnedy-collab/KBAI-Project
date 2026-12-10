# Known limitations

Written from what was observed, not from what would be convenient. Numbers refer to `eval_results/latest.json`
(run 2, Qwen3-1.7B), `eval_results/run1_baseline.json` (run 1) and `eval_results/claude-haiku-5-5/latest.json` (run 3,
Claude Haiku 5.5); see `docs/EVALUATION.md`. Items marked *(Qwen)* were observed with the 1.7B model and did not reappear
with Claude Haiku 5.5 (EVALUATION.md section 5.5); items marked *(Claude)* were found in run 3.

## Found with Claude Haiku 5.5 (run 3)

* **Claim splitting breaks when the model puts the citation after the full stop** *(Claude, pipeline bug, FIXED in the code afterwards; the saved runs predate the fix)*.
  `split_claims` (`kbai/agents/citations.py`) turns "... 21 days. [1]" into a sentence without a citation plus an empty
  sentence holding only `[1]`. The Verifier then (correctly, given its input) reports "claim 1 cites no passages", the
  Generator repeats the format, and the run ends as `failed / revision_limit`. This caused both failed agentic runs of
  run 3 (q03, q18) and cost Agentic RAG about two questions. It stayed hidden with Qwen because the Qwen Verifier passed such answers. `split_claims` now moves a
  marker written after the full stop in front of it (two regression tests). **Run 4 repeated the Claude evaluation with the fix**: q03 and q18 are
  now answered and correct, with 0 failed agentic runs (EVALUATION.md section 6). The same splitting error also corrupted the `claim_support` metric of the saved runs (the metric scored an empty
  sentence): recomputed offline with `python docs/rescore_claim_support.py`, Qwen's Agentic RAG falls from 0.96 to 0.86 and
  Traditional RAG rises from 0.87 to 0.89, so the earlier "higher claim support" for Agentic RAG was an artifact; the Claude figures do not change.
* **The Router can send an institution question to the general-knowledge route** *(Qwen q26, Claude q25)*: "How can I
  try out for the university football team?" was answered from general knowledge, labelled as such, instead of abstaining.
* **Ambiguity** *(Qwen, partly Claude)*: with Claude, Agentic RAG asked for clarification on 2 of 3 ambiguous questions;
  on the third it ran all retrieval rounds and ended in an abstention whose text lists the different deadlines it found.
  Traditional RAG never clarifies (the pipeline has no such step).
* **Claude runs are not deterministic and were run twice.** The API rejects `temperature` for this model, so default
  sampling is used. Between run 3 and run 4 (same code except the splitter fix) the answer text differed on 26 of 26 Direct LLM
  questions, 19 of 26 Traditional and 25 of 26 Agentic ones; the correctness flags of Direct LLM and Traditional RAG did not change, but one
  agentic question (q21, an ambiguous one) flipped because the Router chose a different route. The agentic lead over Traditional RAG
  (0.85 and 0.89 vs 0.79; 22 and 23 vs 19 questions) is consistent across the two runs but small, and two runs are not a variance estimate.
* **Prompts were tuned for the 1.7B model and not changed for Claude**, and `max_tokens` is 1024 for Claude against 400
  for Qwen. Latencies of the two runs are not comparable (API vs local CPU). Using the API sends the corpus passages and
  questions to an external service (the evaluation corpus is fictional).
* **The Direct LLM baseline gets credit for generic guesses** (q02 "15 to 30 minutes", q17 "3.0" contain the reference
  key fact by chance) and for hedging answers that the abstention / clarification detector accepts.

## Model quality (the dominant limitation with the default model)

* **The chat model is small** *(Qwen)*. Everything runs locally on a CPU with Qwen3-1.7B so that the project is reproducible
  without an API key. A 1.7B model makes mistakes a larger model would not, and several of the system's failures are
  its mistakes, not design failures:
  * *Arithmetic and number selection.* On "50% scholarship, 15 credit hours" the Generator multiplied by 5,000 EGP
    (the graduate rate) instead of 3,500 EGP, and the Verifier passed it. The faithfulness metric did not catch it
    either, because 5,000 does occur in a cited passage (see below).
  * *Ambiguity detection.* The Router asked for clarification on none of the three ambiguous questions in the
    evaluation, in either run (on a separate 14-case routing check it routed 12 of 14 correctly after one prompt revision, 7 of 14
    with the first prompt; the two remaining misses were vague questions). Direct LLM asked for clarification more often than either RAG system because it has no documents
    to pull it toward an answer.
  * *Follow-up rewriting.* One follow-up lost the key word ("And for graduate students?") when rewritten.
  * *Malformed JSON.* The model sometimes emits near-valid JSON or breaks a schema rule. Every agent gets one repair
    attempt that shows the model its error. The repair reduced agentic failed runs from 4 (run 1) to 3 (run 2) of 26:
    it fixed one grader reply but the model repeated its mistake on two others, and a verifier reply stayed invalid.
    Such steps fail as `status: failed`, never hidden.
* **The Verifier is the same model as the Generator**, with either backend. It cannot reliably catch the Generator's own blind spots. Its
  deterministic checks (citation validity, markers, labels) are reliable; its judgement of whether a claim is true is
  only as good as the model.
* **Greedy decoding, one run per question.** Results are deterministic for a given machine but come from a single run;
  with 26 questions, one question moves a category by 4-33 percentage points. Differences of a few points are not
  significant, and no confidence intervals are reported.

## Orchestration behaviour

* **Agentic RAG is slow**: on average 6.1 model calls and 134 s per question on a CPU in run 2 (125 s in run 1),
  against 1 call and 24 s for Traditional RAG. Questions whose evidence is judged insufficient run all retrieval rounds (up to 3) before stopping,
  which took 3-5 minutes each.
* **The Grader can be too strict.** For two multi-document questions the retry loop ran to its limit and the system
  answered "not enough evidence" although retrieval had found every expected document (retrieval recall 1.0) and
  Traditional RAG answered them. The Supervisor does not yet fall back to a partial answer ("here is what the documents
  say; this part is missing") when some sub-questions are covered.
* **The general-knowledge route can answer questions about the user's institution.** "What is the dress code on
  campus?" was routed to `general`; the answer was correctly labelled "not from the uploaded documents" but is not the
  abstention the dataset expects, and may be wrong.
* No multi-turn clarification state: a clarifying question is returned as the answer; the user's reply is treated as a
  new message with the conversation as history.

## Evaluation validity

* **Small, self-authored benchmark.** The 20 documents and 26 questions were written for this project (fictional
  university handbook), by the same effort that built the system. The documents are short (about 2 KB). Real documents
  are longer, messier and contain tables and scans.
* **Rule-based scoring.** Correctness checks that the reference key facts appear in the answer; it does not penalise
  extra wrong statements in a long answer, and it accepts an answer that contains an abstention phrase even if the same
  answer also hallucinates. `claim_support` is a lexical proxy (figures and content words found in the cited text) and
  cannot tell that a number belongs to a different row of a table. No LLM judge or human grading was used.
* **The abstention pattern was widened after run 1** ("not provided in the given passages" had been missed). The change
  is generic and applies to all three systems; it was found by reading run 1's failures, so the final numbers are not
  from a blind test.
* **Router prompt development.** The Router prompt was tuned on a separate 14-case routing check whose cases were
  written by the developer; one of them ("What is the deadline?") coincides with an evaluation question (q20), although
  it is not used as a prompt example. Evaluation questions were not used as few-shot examples.
* **Evaluation-corpus bias.** English only; the default embedder and reranker are English-oriented.

## Product limitations

* Streamlit runs a chat turn synchronously: the page is busy while the model works (live agent steps are shown);
  several users at once share one model instance behind a lock.
* PDF support is text extraction only (no OCR, no table understanding); scanned PDFs yield an indexing error.
* Storage is local JSON/NumPy files, fine for hundreds of chunks, not for large corpora (brute-force search).
* No authentication or per-user separation; do not expose the app to untrusted users.
* Prompt-injection hardening is structural (untrusted text is passed as JSON data and the model is told not to follow
  it) plus deterministic citation checks; it has not been red-teamed.
* `examples/kb_screen.py` (the Task 1 screen) is kept for compatibility; `app.py` has its own Knowledge Base screen.
