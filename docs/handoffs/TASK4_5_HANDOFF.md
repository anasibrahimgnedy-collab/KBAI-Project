# Handoff: Tasks 4 and 5 (and supporting tasks A-D)

State at the end of this stage: all five tasks are implemented, 305 offline tests pass, and a full real-model
evaluation (26 questions x 3 systems) is saved in `eval_results/`.

## What exists

| Piece | Files | Notes |
|---|---|---|
| Generator, Verifier | `kbai/agents/generator.py`, `kbai/agents/verifier.py`, `kbai/agents/citations.py` | Aliases S1..Sn in the prompt are rewritten to `[n]` = `citations[n-1]`; deterministic checks run before the model check. |
| Memory | `kbai/service/memory.py` | One JSON file, atomic writes, sessions isolated, history capped. |
| Model backend | `kbai/llm/llm_backend.py` | `HFChatLLM` (default `Qwen/Qwen3-1.7B`) wrapped in `LLMClient`, which counts calls, tokens and seconds; one client is shared by all agents and all three evaluated systems. |
| JSON repair | `kbai/agents/agent_base.py` `ask_checked` | One repair attempt that shows the model its error; `parse` callbacks must be side-effect free. |
| Backend facade | `kbai/service/backend.py` `AppBackend` | The only object the GUI calls. Settings are validated before anything changes. |
| GUI | `app.py`, `kbai/gui/gui_helpers.py` | Six screens; env vars `KB_DATA_DIR`, `KB_LLM`, `KB_EMBEDDER`, `KB_EVAL_DIR`. |
| Evaluation | `kbai/evaluation.py`, `run_evaluation.py`, `eval_data/` | Rule-based scoring; no model judge. |
| Documentation | `docs/` | Architecture, evaluation (with results), limitations, test results, requirements trace, diagrams, screenshots. |
| PDFs | `reports/`, built by `docs/pdf/build_pdfs.py` | Project report plus one explainer per task; numbers come from `eval_results/*.json` and pytest collection. |

## Headline result (run 2)

Correctness: Direct LLM 0.19, Traditional RAG 0.70, Agentic RAG 0.57. Citation validity 1.00 for both RAG systems;
retrieval recall 0.87 (Traditional) vs 1.00 (Agentic); agentic failed runs 3 of 26; mean latency 10.6 / 23.8 / 134.4 s.
Agentic RAG did **not** beat Traditional RAG with this model. See `docs/EVALUATION.md` section 4 for the per-question
analysis and `docs/KNOWN_LIMITATIONS.md` for the causes.

Run 2 followed two generic fixes made after reading run 1 (schema-violation repair; wider abstention pattern); both
runs are kept (`run1_baseline.*`, `latest.*`).

## Where to continue

1. **Evidence Grader strictness** (q12, q14): when some sub-questions are covered and retrieval is exhausted, answer
   from the covered part and say what is missing, instead of stopping with "insufficient evidence".
2. **Ambiguity detection**: the Router never asked for clarification on the evaluation's ambiguous questions.
3. **Follow-up rewriting** must keep qualifiers such as "graduate" (q17); the repair path does not yet check this.
4. ~~Run the evaluation with a stronger model~~ done: `claude-haiku-5-5` via `anthropic:` (EVALUATION.md section 5, `eval_results/claude-haiku-5-5/`). Agentic 0.85 vs Traditional 0.79 vs Direct 0.32, one run. Repeat it to measure variation.
4b. ~~Fix `split_claims`~~ done (marker after the full stop is moved in front of it; regression tests). The Claude evaluation was rerun with the fix (`eval_results/claude-haiku-5-5-fixed/`, EVALUATION.md section 6): q03 and q18 are correct, 0 failed runs, Agentic 0.89 vs Traditional 0.79; run 3 stays as the pre-fix record. Note the same bug corrupted `claim_support` in runs 1-3 (`python docs/rescore_claim_support.py`).
5. The Qwen run 2 was not repeated after the `split_claims` fix (only its `claim_support` was recomputed offline).
6. Add a second, independent question set or human grading; the current benchmark is small and self-authored.

## Gotchas

* Keep the same embedding model for indexing and retrieval; changing model or chunking sets `needs_rebuild`.
* `python -m pytest -q` collects `tests/test_kb.py` too, via `pytest.ini`.
* The GUI runs a chat turn synchronously; the first question after start-up loads the models (about a minute on a CPU).
* `docs/screenshots/capture_screenshots.js` waits for Streamlit to become idle before each shot; an earlier version
  captured greyed, stale pages.
