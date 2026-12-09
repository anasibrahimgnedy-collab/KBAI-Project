# Requirement Matrix (Task 3)

Statuses: `VERIFIED` only with executed evidence. Evidence = pytest node names in `test_*.py` (run: 215 passed; 164 new).
"Doubles" = scripted agents / model stand-ins; none of these tests measure real-LLM quality (see R-021).

| ID | Requirement (summary) | Implementation | Status | Evidence | Gap / note |
|---|---|---|---|---|---|
| R-001 | BaseAgent-style `run(state)->result` | `kbai/agents/agent_base.py` (`BaseAgent`, `LLMAgent`); Task 2 agents are duck-typed | VERIFIED | `test_base_agent_turns_exceptions_into_error_results`; every agent test; `test_end_to_end_with_real_retriever_reranker_and_grader` | Task 2 classes do not inherit `BaseAgent` (left unchanged); the contract is structural. |
| R-002 | Shared state schema | `kbai/orchestration/shared_state.py` `SharedState`, `OrchestratorConfig` | VERIFIED | `test_config_validation`; `test_events_decisions_counters_and_listener`; `test_decide_*` | |
| R-003 | Supervisor owns state, selects next agent/stop, retries, failures, events | `kbai/orchestration/supervisor.py` | VERIFIED | `test_decide_transitions` (17 cases), `test_simple_knowledge_question_*`, `test_technical_grader_error_*`, `test_events_decisions_counters_and_listener`; 15/15 injected Supervisor bugs caught | |
| R-004a | Router contract: route + short summary, validated | `kbai/agents/router.py` | VERIFIED | `test_router_*` (valid, clarify, normalization, 6 invalid outputs, input validation, injection-as-data) | |
| R-005a | Planner contract: simple/complex, subquestions, plan | `kbai/agents/planner.py` | VERIFIED | `test_planner_*` | |
| R-006a | Rewriter contract: follow-up + retry without repeats | `kbai/agents/query_rewriter.py` | VERIFIED | `test_rewriter_*` (case/punctuation-insensitive repeat dropping, exhaustion) | |
| R-007 | Tool registry, parameter validation, structured results/errors | `kbai/orchestration/tool_registry.py` | VERIFIED | `tests/test_tool_registry.py` (16 tests incl. real retrieval tool, stale index) | |
| R-008 | Validate LLM JSON before use | `kbai/llm/llm_json.py`; per-agent field checks; Supervisor `_v_*` validators | VERIFIED | `test_parse_json_object_rejects`, `test_field_helpers_are_strict`, `test_*_rejects_invalid_model_output`, `test_crashes_and_malformed_results_are_contained` | |
| R-009 | Independent, no hard-coded outputs | Agents build prompts from inputs; no canned answers | VERIFIED (structure) | `test_router_prompt_is_built_from_the_new_question`, end-to-end test with data-driven LLM double | Real-model generality is R-021. |
| R-010 | Bounded retries/stop conditions | `OrchestratorConfig` limits + `max_steps` | VERIFIED | `test_retry_limit_stops_*`, `test_search_exhaustion_*`, `test_endless_revision_requests_are_bounded`, `test_endless_requests_for_more_evidence_*`, `test_global_step_cap_*` | |
| R-011 | Unit tests for each agent and key transitions | 3 test files | VERIFIED | 164 tests; `test_decide_transitions` | |
| R-012 | Clarification returned, run stops | `decide`/`_do_stop` | VERIFIED | `test_clarification_is_returned_and_run_stops`, `test_unresolvable_follow_up_asks_the_user`, `test_invalid_question_stops_*` | |
| R-013 | General question bypasses retrieval, labelled, no invented citations | | VERIFIED | `test_general_question_bypasses_retrieval`, `test_general_answer_with_document_citations_is_never_accepted` | Labelling text is the Generator's job (Task 4); Supervisor enforces `grounded=False` and no citations. |
| R-014 | Complex question split and searched with explicit plan | | VERIFIED | `test_complex_question_is_split_and_searched_with_the_plan` | |
| R-015 | Failed/ambiguous search rewritten, never repeated | | VERIFIED | `test_insufficient_evidence_rewrites_*`, `test_repeated_rewrite_falls_back_*`, `test_retry_rewriter_failure_*` | |
| R-016 | Insufficient evidence → bounded retry or clear stop | | VERIFIED | `test_retry_limit_stops_with_explicit_insufficient_evidence_message`, `test_empty_knowledge_base_*` | |
| R-017 | Records which agents ran, order, decisions, failures, retry counts | `events`, `decisions`, `errors`, `counters` | VERIFIED | `test_events_decisions_counters_and_listener`, `test_technical_grader_error_*`, `test_result_is_json_serializable_*` | |
| R-018 | Verification failure routing (revise / retrieve more) | `_register_verdict` | VERIFIED | `test_verifier_revision_*`, `test_verifier_requesting_more_evidence_*`, `test_general_answer_that_needs_documents_is_rerouted_once`, `test_answer_citing_non_accepted_chunks_*` | Against Verifier **doubles** only. |
| R-019 | Finish: answer+sources, or explicit insufficient/failure message | `_finish` | VERIFIED | `test_simple_knowledge_*`, `test_retry_limit_*`, `test_persistent_grader_error_*`, `test_retriever_errors_fail_the_run_*` | |
| R-020 | Events/decisions consumable by Task 5, no chain-of-thought | event schema, `on_event` listener | VERIFIED (producer side) | `test_events_decisions_counters_and_listener`, `test_a_failing_event_listener_*` | Task 5 screen not built; consumption unverified. |
| R-021 | Router/Planner/Rewriter behave sensibly with a real LLM on real questions | prompts in the three agents | BLOCKED | — | No LLM is available in this container (no torch/transformers/network model); 20-document corpus and 20 reference questions do not exist yet. Unblock: run with the team's shared LLM on the reference set and review routing/plans/rewrites. |
| R-022 | Integration with real Generator/Verifier | contracts in `docs/handoffs/TASK3_HANDOFF.md` | BLOCKED | — | Task 4 not available; contracts proposed and tested with doubles only. |


> **Update (Tasks 4-5 stage):** R-021 and R-022 are no longer blocked; see `docs/REQUIREMENTS_TRACE.md` for their re-assessment against the real model and the real Generator/Verifier.
