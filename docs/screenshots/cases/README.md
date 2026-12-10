# GUI cases: screenshots of every screen and its states

53 screenshots of the running Streamlit app, covering each of the six screens in its different cases (empty, success, warning,
error, live progress, edge cases). The six overview shots in `docs/screenshots/0*.png` show one typical state per screen; this
folder shows the rest. `manifest.json` lists every file with its screen, case and the phase that produced it.

**How they were made.** Every image is a real screenshot of the real application (real backend, real indexes, real model
calls). Nothing is mocked and no screen was edited. They were driven by `docs/screenshots/capture_cases.js` (Playwright) against
Streamlit instances started with `docs/screenshots/run_case_apps.sh`. Edge-case upload files come from
`docs/screenshots/make_case_fixtures.py`. Images are 1400 px wide at 1.5x and were palette-quantised (256 colours) to keep the
repository small; text stays readable.

**Model and data.**

* Chat, Sources, Agent Activity and the GUI evaluation runs use **Claude Haiku 5.5 through the Anthropic API**
  (`KB_LLM=anthropic:claude-haiku-5-5`) with the real MiniLM embedder over the fictional NVU evaluation corpus (20 text files)
  plus the generated sample PDF. Only that fictional corpus and the questions are sent to the API.
* Claude's answers are sampled (the API rejects `temperature` for this model), so re-running the script gives different wording
  and occasionally a different route. The captions describe what each screen shows, not a fixed text.
* `eval-05` to `eval-08` show the saved full Claude run (`eval_results/claude-haiku-5-5-fixed`); `eval-09` and `eval-10` show the
  saved Qwen3-1.7B run (`eval_results/latest.json`, which predates the `split_claims` fix). Both were loaded read-only from
  copies. Runs started from the GUI (`eval-02` to `eval-04`, `eval-11`) wrote only to scratch evaluation folders, so the committed
  results were not touched.
* `chat-12`, `activity-07` and `sources-07` were produced by deliberately starting the app with an invalid API key, so the
  language model cannot be reached. The 401 message in them is the real error the application shows.
* `kb-11` and `chat-13` come from an index built with another embedding model (hashing instead of MiniLM).

## Reproducing

```bash
# 1. main instance: fresh data dir, real model (ANTHROPIC_API_KEY must be set in the environment, never committed)
docs/screenshots/run_case_apps.sh main 8801 /tmp/gui/main_data /tmp/gui/main_eval anthropic:claude-haiku-5-5
python docs/screenshots/make_case_fixtures.py /tmp/gui/fixtures        # edge-case upload files
export NODE_PATH=$(npm root -g)
for ph in main kbops chat views tail evalrun live; do node docs/screenshots/capture_cases.js $ph http://localhost:8801 eval_data/corpus /tmp/gui/fixtures; done
# 2. saved results (read-only copies of eval_results/...), hash embedder is enough
docs/screenshots/run_case_apps.sh saved 8802 /tmp/gui/saved_data /tmp/gui/ev_claude anthropic:claude-haiku-5-5 hash   # eval_results/claude-haiku-5-5-fixed copied to /tmp/gui/ev_claude
docs/screenshots/run_case_apps.sh qwen  8803 /tmp/gui/qwen_data  /tmp/gui/ev_qwen   hf:Qwen/Qwen3-1.7B hash          # eval_results/latest.json copied to /tmp/gui/ev_qwen
node docs/screenshots/capture_cases.js saved http://localhost:8802 ; node docs/screenshots/capture_cases.js qwen http://localhost:8803
# 3. failure and stale-index cases: copies of main_data; ANTHROPIC_API_KEY=invalid for "failed"; embedder hash for "stale"
# 4. a tiny GUI run for the "no failed cases" view: a fresh instance, then phase "nofail"
```

(`make_case_fixtures.py` takes the output folder as its argument; see its header.)

## Index

### Knowledge Base (11)

| File | Case |
|---|---|
| [`kb-01-empty.png`](kb-01-empty.png) | Empty knowledge base: zero counters, "upload to get started" hint |
| [`kb-02-files-selected.png`](kb-02-files-selected.png) | 20 files chosen, not yet indexed (the Index button is enabled) |
| [`kb-03-bulk-indexed.png`](kb-03-bulk-indexed.png) | Bulk upload: "20 of 20 files indexed" (only failures are listed for large uploads), document table filled |
| [`kb-04-edge-files-selected.png`](kb-04-edge-files-selected.png) | Four edge-case files chosen: a duplicate, an empty file, a PDF without text, a normal PDF |
| [`kb-05-mixed-outcomes.png`](kb-05-mixed-outcomes.png) | Per-file outcomes: duplicate refused, empty file refused, PDF without text "may need OCR", sample PDF indexed |
| [`kb-06-unsupported-type.png`](kb-06-unsupported-type.png) | Unsupported file type (.docx) is rejected by the uploader |
| [`kb-07-inspect-chunks.png`](kb-07-inspect-chunks.png) | Chunk inspector of a PDF: chunk ids and page numbers |
| [`kb-08-remove-confirm.png`](kb-08-remove-confirm.png) | Removal needs an explicit confirmation (the failed scan is selected, its error is in the table) |
| [`kb-09-removed.png`](kb-09-removed.png) | After removal: confirmation message with the number of chunks removed |
| [`kb-10-rebuilt.png`](kb-10-rebuilt.png) | Rebuild index: success message with chunk and document counts |
| [`kb-11-index-out-of-date.png`](kb-11-index-out-of-date.png) | Index built with another embedding model: warning that it must be rebuilt |

### Chat (13)

| File | Case |
|---|---|
| [`chat-01-no-documents.png`](chat-01-no-documents.png) | No documents yet: the screen tells the user to add documents first |
| [`chat-02-empty-conversation.png`](chat-02-empty-conversation.png) | Documents present, empty conversation: the input hint |
| [`chat-03-live-progress.png`](chat-03-live-progress.png) | While the agents work: the live step feed (Router, Planner, Retrieval ...) fills in as each agent finishes |
| [`chat-04-answered.png`](chat-04-answered.png) | Answered: cited answer with status, route, duration and LLM calls |
| [`chat-05-follow-up.png`](chat-05-follow-up.png) | Follow-up in the same conversation ("And what if I am on academic probation?") resolved from the history |
| [`chat-06-pdf-source.png`](chat-06-pdf-source.png) | Answer from the uploaded PDF |
| [`chat-07-clarification.png`](chat-07-clarification.png) | Ambiguous question: the system asks a clarifying question instead of guessing |
| [`chat-08-insufficient-evidence.png`](chat-08-insufficient-evidence.png) | Topic not in the documents: "Not enough evidence" warning, no invented answer |
| [`chat-09-general-knowledge.png`](chat-09-general-knowledge.png) | General-knowledge route: labelled as not from the uploaded documents (see KNOWN_LIMITATIONS: the Router may choose it for institution questions) |
| [`chat-10-conversation-list.png`](chat-10-conversation-list.png) | Conversation selector open: every conversation with its message count |
| [`chat-11-history-cleared.png`](chat-11-history-cleared.png) | After "Clear history": the conversation is empty again |
| [`chat-12-failed.png`](chat-12-failed.png) | The language model cannot be reached (invalid API key): a readable "Failed" message, not a crash |
| [`chat-13-auto-rebuild.png`](chat-13-auto-rebuild.png) | Asking with an out-of-date index: it is rebuilt automatically and the user is told |

### Sources (7)

| File | Case |
|---|---|
| [`sources-01-no-answers.png`](sources-01-no-answers.png) | No answers yet |
| [`sources-02-cited-answer.png`](sources-02-cited-answer.png) | Cited sources (expandable passages), which source supports which statement, verifier verdict |
| [`sources-03-pdf-page.png`](sources-03-pdf-page.png) | Source from a PDF: page number shown |
| [`sources-04-no-citations.png`](sources-04-no-citations.png) | Answer without citations (a clarifying question) |
| [`sources-05-general-knowledge.png`](sources-05-general-knowledge.png) | General-knowledge answer: "cites no documents (answered from general knowledge)" |
| [`sources-06-two-answers-picker.png`](sources-06-two-answers-picker.png) | Conversation with two answers (a question and its follow-up): the Answer picker lists both, newest first |
| [`sources-07-failed.png`](sources-07-failed.png) | Failed answer: no sources |

### Agent Activity (7)

| File | Case |
|---|---|
| [`activity-01-no-answers.png`](activity-01-no-answers.png) | No answers yet |
| [`activity-02-answered.png`](activity-02-answered.png) | Answered question: outcome, route, timeline of every agent step, counters, token usage |
| [`activity-03-follow-up.png`](activity-03-follow-up.png) | Follow-up (newest answer of a two-question conversation): "Question used for search" shows the rewritten standalone question |
| [`activity-04-insufficient-evidence.png`](activity-04-insufficient-evidence.png) | Not enough evidence: retrieval attempts, Supervisor decisions and the missing information |
| [`activity-05-clarification.png`](activity-05-clarification.png) | Clarification: the Router stops the workflow after one step |
| [`activity-06-general-knowledge.png`](activity-06-general-knowledge.png) | General-knowledge route: Router, Generator, Verifier, no retrieval |
| [`activity-07-failed.png`](activity-07-failed.png) | Failed run: the timeline and an Errors table show where and why it stopped |

### Retrieval Settings (4)

| File | Case |
|---|---|
| [`settings-01-defaults.png`](settings-01-defaults.png) | Default settings (hybrid, top-k 5, chunks 800/150) |
| [`settings-02-saved.png`](settings-02-saved.png) | Valid change (top-k 7) saved |
| [`settings-03-invalid.png`](settings-03-invalid.png) | Invalid combination (overlap larger than chunk size) refused with a clear message; nothing changed |
| [`settings-04-chunking-rebuild.png`](settings-04-chunking-rebuild.png) | Chunking change (600/100): saved and the index rebuilt automatically |

### Evaluation (11)

| File | Case |
|---|---|
| [`eval-01-no-results.png`](eval-01-no-results.png) | No saved results: the run panel is open and a hint is shown |
| [`eval-02-run-options.png`](eval-02-run-options.png) | Run panel: categories, questions per category (1) and systems |
| [`eval-03-running.png`](eval-03-running.png) | A run in progress: progress bar and the last finished question / system |
| [`eval-04-finished.png`](eval-04-finished.png) | Run finished: results table for the sample (15 runs), saved to disk |
| [`eval-05-loaded-results.png`](eval-05-loaded-results.png) | Saved full run loaded (Claude Haiku 5.5, 26 questions): comparison tables, run panel collapsed |
| [`eval-06-example-clarification.png`](eval-06-example-clarification.png) | Example question where the systems disagree (q20, ambiguous): only Agentic RAG asked a clarifying question and is marked correct |
| [`eval-07-example-multi-document.png`](eval-07-example-multi-document.png) | Example (q13, multi-document): only Agentic RAG is marked correct, Direct LLM and Traditional RAG are not |
| [`eval-08-failed-cases-claude.png`](eval-08-failed-cases-claude.png) | Failed cases table for Agentic RAG (Claude Haiku 5.5 run): "failed" here means every non-correct run, listed with its status and answer; 3 of 26 questions |
| [`eval-09-example-failed-run.png`](eval-09-example-failed-run.png) | Example of a technically failed run (Qwen3-1.7B, q18, Agentic RAG: revision limit reached; this run predates the split_claims fix): the failure is shown, not hidden |
| [`eval-10-failed-cases-qwen.png`](eval-10-failed-cases-qwen.png) | Failed cases table for Agentic RAG (Qwen3-1.7B run): includes q18 with status "failed" (revision limit; the run predates the split_claims fix) |
| [`eval-11-no-failed-cases.png`](eval-11-no-failed-cases.png) | Failed cases view when the selected system has no failed case ("No failed cases for this system."); result of a 2-run GUI evaluation |

## Observed quirks (found while taking these screenshots)

These are real behaviours of the current GUI, left unchanged here. They are small, but a reader of the screenshots can see them.

1. **Conversation label is stale after a turn.** The Chat "Conversation" selector is drawn before the new turn is stored, so it
   still reads "New conversation (0 messages)" right after the first answer (`chat-04` ... `chat-09`). It is correct after the next
   interaction or a reload (`chat-10`).
2. **Answer picker label can be stale when the conversation is switched.** On Sources and Agent Activity, switching the
   Conversation selector without reloading can leave the previous conversation's text in the "Answer" picker while the question
   and content below are already the new ones (the message index is the same). Every Sources/Activity image in this folder
   was therefore taken after a fresh page load.
3. **Not-enough-evidence message is shown twice** (a warning box and the same text again below it, ending in ".."): `chat-08`.
4. **"Failed cases" means every non-correct run**, not only technical failures (`eval-08`, `eval-10`). A technical failure is
   the row with status `failed` (q18 in `eval-10`).
5. The success line after a GUI evaluation always says "saved to eval_results/latest.json", even when `KB_EVAL_DIR` points elsewhere
   (`eval-04`).
6. The Agentic RAG "Not enough evidence" run in `chat-08` used 16 agent calls and 12 s before giving up: the Supervisor retried the
   search three times (see `activity-04`).
