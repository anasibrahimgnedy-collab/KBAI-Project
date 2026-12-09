# Implementation Plan (Task 3) — with outcome

All tasks were executed in dependency order; each was verified with `python -m pytest <file> -q` before moving on.

| Task | Covers | Goal | Files | Acceptance / verification | Outcome |
|---|---|---|---|---|---|
| T-001 | R-008 | Strict LLM JSON helpers | `kbai/llm/llm_json.py` | invalid/prose-wrapped JSON rejected; strict bool/enum | Done — `tests/test_agents.py::test_parse_json_object_*`, `test_field_helpers_*` |
| T-002 | R-001 | BaseAgent/LLMAgent, input cleaning | `kbai/agents/agent_base.py` | exceptions become error results; input validation | Done |
| T-003 | R-007 | Tool registry + retrieval tool | `kbai/orchestration/tool_registry.py` | structured errors for all invalid calls | Done — `tests/test_tool_registry.py` (16) |
| T-004 | R-002, R-010 | State schema and bounded config | `kbai/orchestration/shared_state.py` | invalid limits rejected | Done — `test_config_validation` |
| T-005 | R-004a–R-006a, R-008, R-009 | Router, Planner, Query Rewriter | `kbai/agents/router.py`, `kbai/agents/planner.py`, `kbai/agents/query_rewriter.py` | contracts, invalid outputs, no repeated queries, non-mutation | Done — `tests/test_agents.py` (76) |
| T-006 | R-003, R-010, R-012–R-019 | Supervisor state machine (`decide` + handlers) | `kbai/orchestration/supervisor.py` | all workflow cases; bounded loops; failures vs evidence decisions | Done — `tests/test_supervisor.py` (72) |
| T-007 | R-017, R-020 | Events, decisions, counters, listener | `kbai/orchestration/supervisor.py` | schema + JSON serializable | Done |
| T-008 | all | Bug-injection check of test strength | scratchpad script (not shipped) | 15 mutants killed | Done — 15/15 killed |
| T-009 | R-011 | Integration with real Task 2 agents | `tests/test_supervisor.py::test_end_to_end_*` | real Retriever/Reranker/Grader + Supervisor | Done |
| T-010 | docs | Handoff, README, demo | `docs/handoffs/TASK3_HANDOFF.md`, `README.md`, `examples/demo_orchestration.py` | demo runs; docs match behaviour | Done |
| T-011 | R-021, R-022 | Real-LLM and Task 4 integration | — | see matrix | **Open (blocked by external inputs)** |

Rollback: all changes are new files plus an additive README edit; deleting the new files restores the Task 2 package.
