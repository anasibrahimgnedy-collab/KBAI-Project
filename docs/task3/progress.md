# Progress / Handoff (Task 3)

**Last verified checkpoint:** 215 tests pass in the project folder and in a clean copy; demo runs.

**Done this session:** T-001 – T-010 (see `implementation-plan.md`): LLM-JSON validation, BaseAgent, tool registry, shared state/config,
Router, Planner, Query Rewriter, Supervisor (conditional workflow, bounded retries, events/decisions/counters), tests, demo, handoff, README.

**Files changed:** 8 new modules, 3 new test files, `examples/demo_orchestration.py`, `docs/handoffs/TASK3_HANDOFF.md`, `docs/task3/*`; additive edit to `README.md`.
Nothing else was modified.

**Open items (priority order):**
1. R-022 — wire the real Generator/Verifier (Task 4) to the contracts in `docs/handoffs/TASK3_HANDOFF.md`; adjust field names in `kbai/orchestration/supervisor.py` validators (`_v_generate`, `_v_verify`) if the team's schema differs.
2. R-021 — run Router/Planner/Rewriter with the shared LLM on the 20 reference questions; review routing, plans, rewrites and JSON-compliance; tune prompts/limits.
3. Task 5 — consume `events`/`decisions`/`sources`/`counters`; pass retrieval settings through `settings`.
4. Team decisions listed under "Design decisions to confirm" in `docs/handoffs/TASK3_HANDOFF.md` (Planner only for Router-`complex`; history supplied by memory).

**Blockers:** no LLM/corpus/Task 4 available in this environment.

**Exact next action:** obtain the shared `llm(prompt)->str` adapter and run `build_supervisor(kb, llm, generator, verifier)` on a few real questions; inspect `result['events']` and `result['decisions']`.
