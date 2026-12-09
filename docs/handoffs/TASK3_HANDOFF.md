# Task 3 — Intelligent Agents & Orchestration

## Files and execution

Place these files at the project root next to Task 1/2's files (all Task 1 and Task 2 files are unchanged):

| File | Purpose |
|---|---|
| `kbai/llm/llm_json.py` | Strict validation of LLM JSON (single Markdown fence allowed, no surrounding prose, strict booleans/enums). |
| `kbai/agents/agent_base.py` | `BaseAgent` / `LLMAgent`, input cleaning (history, KB overview), `normalize_query`. |
| `kbai/orchestration/tool_registry.py` | `ToolRegistry`, `Param`, `build_retrieval_registry()` (tools `retrieve`, `get_chunk`). |
| `kbai/orchestration/shared_state.py` | `SharedState` schema and `OrchestratorConfig` (all limits). |
| `kbai/agents/router.py`, `kbai/agents/planner.py`, `kbai/agents/query_rewriter.py` | The three LLM agents of this task. |
| `kbai/orchestration/supervisor.py` | `Supervisor`, `Step`, `build_supervisor()`. |
| `tests/test_tool_registry.py`, `tests/test_agents.py`, `tests/test_supervisor.py` | 164 tests. |
| `examples/demo_orchestration.py` | Offline demo with **rule-based stand-ins** (not a model evaluation). |

No new dependencies. No LangChain/LangGraph/CrewAI/AutoGen/LlamaIndex.

```powershell
python -m pytest tests/test_kb.py tests/test_retriever.py tests/test_evidence.py tests/test_tool_registry.py tests/test_agents.py tests/test_supervisor.py -v
python examples/demo_orchestration.py
```

## Using the Supervisor (for Tasks 4 and 5)

```python
from supervisor import build_supervisor
from shared_state import OrchestratorConfig

# kb: the SAME KnowledgeBase instance as the application. llm: callable(prompt: str) -> str,
# the same adapter given to the Grader. generator / verifier: Task 4 agents (contracts below).
supervisor = build_supervisor(kb, llm, generator, verifier, config=OrchestratorConfig())
result = supervisor.run(question, session_id='s1', history=history,
                        settings={'retrieval_mode': 'hybrid', 'top_k': 5},   # per-run overrides
                        on_event=ui_callback)                                # optional live events
```

* `history` is a list of `{'role': 'user'|'assistant', 'content': str}` supplied by Task 4's conversation memory
  (last 8 messages, each clipped to 600 characters). The Supervisor stores nothing between runs, so sessions cannot mix.
* `settings` may override any `OrchestratorConfig` field; invalid or unknown values return `status='failed', code='invalid_request'`.
* `Supervisor` can also be built directly: `Supervisor(agents_dict, registry, kb=kb)`; agents are duck-typed `run(dict) -> dict`.

### Final result (JSON-serializable; numpy scores are converted)

| Field | Meaning |
|---|---|
| `status` | `answered` · `clarification_needed` · `insufficient_evidence` · `failed` |
| `code` | machine reason: `verified`, `needs_clarification`, `empty_question`, `question_too_long`, `retrieval_limit`, `search_exhausted`, `empty_knowledge_base`, `revision_limit`, `step_limit`, `invalid_request`, `<agent>_failed`, ... |
| `message` | Text for the user: the answer, the clarification question, or an explicit insufficient-evidence/failure message. |
| `answer`, `grounded`, `citations`, `sources` | Only when `answered`. `sources` are full accepted chunks (id, doc, page, text, scores) for the Sources screen. General answers: `grounded=False`, no citations. |
| `verification` | Last verdict `{verdict, reason, source}`. |
| `route`, `route_summary`, `question_used`, `subquestions`, `retrieval_plan`, `retrieval_attempts` | Decisions for the Agent Activity screen. |
| `partial_evidence`, `missing_information` | On non-answers: what was accepted so far and what is missing. |
| `events` | One per agent/tool execution: `seq, agent, step, attempt, tool, status, started_at, duration_ms, summary, error`. Summaries are built from structured fields; no chain-of-thought is stored. |
| `decisions` | `seq, after_event, decision, reason` (route chosen, planner skipped, retry, fallback, verdict, stop...). |
| `errors`, `failed_agent` | Technical failures (separate from evidence decisions). |
| `counters` | `steps, agent_calls, calls_by_agent, technical_retries, retrieval_rounds, retrieval_queries, revisions` (for Task 5's efficiency metrics). |

**`insufficient_evidence` (valid decision) is never mixed with `failed` (technical failure).** On either, no document-grounded answer is generated.

## Workflow

```
            ┌────────── Router ──────────┐
 clarify ◄──┤ clarify / general / knowledge ├──► general ──► Generator ──► Verifier ──► pass: answered
 (stop)     └─────────────┬──────────────┘                      ▲   revise ──┘ (≤ max_revisions, else failed)
                          │ knowledge                           │   retrieve_more ─► reroute to knowledge (once)
        follow-up? ─► Rewriter(followup) ─► (unresolvable: clarify, stop)
                          │
        Router says complex? ─► Planner (subquestions + retrieval plan)   else: one search, Planner skipped
                          ▼
                 Retriever (one search per planned query, via the tool registry; merge by chunk_id)
                          ▼
                       Reranker ─► Grader ── sufficient ──► Generator ──► Verifier
                          ▲           │ insufficient
                          │           ▼
                          └── Rewriter(retry) → new queries ; none new → another retrieval mode ; none left → stop
                              (≤ max_retrieval_rounds; the Verifier's retrieve_more uses the same budget)
```

Stop conditions: verified answer · clarification needed · retrieval rounds exhausted · no untried query/mode ·
revision limit · agent failed after retries · empty knowledge base · global `max_steps` guard.

### Retry and failure policy (all bounded by `OrchestratorConfig`)

| Situation | Behaviour |
|---|---|
| Any agent returns `status='error'`, raises, returns a malformed result or fails Supervisor validation | Retried `max_agent_retries` (1) time(s); events and `errors` record each attempt. |
| Router keeps failing | Falls back to `knowledge` (safe: grading still guards the answer). |
| Planner keeps failing | One search for the original question. |
| Follow-up rewrite keeps failing | Original question is used. |
| Retry rewrite keeps failing | Another retrieval mode is tried; if none left, stop `insufficient_evidence`. |
| Retriever / Reranker / Grader / Generator / Verifier keep failing | `status='failed'` (not "insufficient evidence"). A stale index (`needs_rebuild`) therefore surfaces as a failure. |
| Grader insufficient | Rewrite → search only new `(query, mode)` pairs → rerank all candidates → re-grade. Evidence accepted earlier is re-added (within `context_budget`) so covered subquestions are not lost. |
| Answer cites a chunk that is not accepted evidence, or a general answer cites documents | Supervisor forces a revision before the Verifier sees it. |

Defaults: `max_retrieval_rounds=3`, `max_agent_retries=1`, `max_revisions=2`, `max_steps=60`, `top_k=5`, `rerank_top_n=5`, `context_budget=6000`.

## Agent contracts

All agents: `run(state: dict) -> dict`, never mutate `state`, return `status` (`ok`/`error`) and `error`. The Supervisor passes each agent
a deep copy containing only the keys below and re-validates every field it relies on.

| Agent | State keys (optional) | Result fields |
|---|---|---|
| `Router(llm)` | `query`; (`history`, `kb_overview`) | `route` (general/knowledge/clarify), `summary`, `is_follow_up`, `complexity` (simple/complex), `clarification_question` |
| `Planner(llm)` | `query`; (`max_subquestions`=4, `kb_overview`) | `complexity`, `subquestions`, `retrieval_plan` [`{subquestion, query}`], `summary`, `notes` |
| `QueryRewriter(llm)` `mode='followup'` | `query`, `history` | `standalone_question`, `needs_clarification`, `clarification_question`, `summary` |
| `QueryRewriter(llm)` `mode='retry'` | `query`; (`missing_subquestions`, `missing_information`, `queries_tried`, `max_queries`=3) | `queries` [`{subquestion, query}`], `dropped`, `exhausted`, `summary` |
| Retriever / Reranker / Grader | as in `docs/handoffs/TASK2_HANDOFF.md` | unchanged |

Router/Planner/Rewriter: `kb_overview = {'documents': n, 'names': [...]}`; the Supervisor builds it from the KB. Planner and Rewriter
never repeat a query: normalized text (case, punctuation, spacing ignored) is compared with everything already tried.

### Proposed Task 4 contracts (not implemented here; tests use doubles)

* **Generator** — state: `query`, `route` (`general`/`knowledge`), `history`, `subquestions`, `accepted_evidence` (empty for general), `feedback` (Verifier reason on revision, else None), `previous_answer`.
  Result: `answer` (nonempty str), `citations` (chunk IDs), `grounded` (bool). Knowledge answers must be `grounded=True` and cite only IDs in `accepted_evidence`; general answers must be `grounded=False` with no citations and labeled as general knowledge in the text.
* **Verifier** — state: `query`, `route`, `answer`, `citations`, `accepted_evidence`, `subquestions`.
  Result: `verdict` (`pass` | `revise` | `retrieve_more`), `reason` (short), optional `missing_information` (list, used to guide the next search).
  The Supervisor treats any other verdict or a malformed result as a technical failure.

## Tool registry

`ToolRegistry.call(name, params)` validates names, required/unknown parameters, types (booleans are not integers), ranges, choices and
nonempty strings, applies defaults, and always returns `{'status', 'tool', 'result', 'error'}` with structured errors
(`unknown_tool`, `invalid_params`, `tool_error`, `tool_failed`). The Supervisor performs every retrieval through the `retrieve` tool;
`describe()` returns JSON schemas of all tools.

## Design decisions to confirm with the team

1. **Planner only when the Router says `complex`** (implements "Planner when complex" and saves an LLM call). The Planner may still downgrade to simple.
2. Router also returns `is_follow_up`, `complexity` and the clarification question; the follow-up rewrite runs only when the Router flags a follow-up and history exists.
3. Conversation history is an input; Task 4 owns storage and session isolation.
4. Same `llm(prompt) -> str` adapter as the Grader. Prompts treat user/document text as untrusted JSON data; this is not a complete prompt-injection defense. All model JSON is validated before use.
5. Event summaries are structured-field summaries; Router/Planner/Rewriter `summary` strings are model-written one-liners limited to 200 characters.

## Test status and limitations

* 215 automated tests pass in the audit container: 51 earlier (Tasks 1–2) + 16 registry + 76 agent + 72 Supervisor. Tests use scripted doubles and the hashing embedder.
  Fifteen deliberately injected Supervisor bugs (e.g. no duplicate-query guard, ignored limits, disabled citation check) were all caught by the suite.
* **Not verified with a real LLM**: Router/Planner/Rewriter prompt quality (routing accuracy, subquestion quality, rewrite usefulness) is unmeasured; small local models may produce JSON that is rejected (the Supervisor then retries once and falls back as described). Measure on the team's 20 reference questions once the shared LLM and dataset exist, and tune prompts/limits.
* Generator/Verifier (Task 4), the GUI and evaluation (Task 5) are not part of this package; `examples/demo_orchestration.py` uses placeholders for them.
* Rewriter retry deduplication is by exact normalized text; paraphrases are legitimate "new" queries.
* `Supervisor.run()` keeps no per-run state on the instance, so one instance can serve many sessions. Concurrent runs were not tested, and the KnowledgeBase must not be mutated during a run (Task 2 note).

## Remaining team work

* Task 4: implement Generator/Verifier to the contracts above (or tell us the changes needed), conversation memory feeding `history`.
* Task 5: pass retrieval mode/Top-K via `settings`, render `events`/`decisions`/`sources`, use `counters` for efficiency metrics, run the same questions through Direct LLM, Traditional RAG and this Supervisor.
