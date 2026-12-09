# Requirements trace (Tasks 4, 5 and supporting tasks A-D)

Task 3 requirements R-001..R-022 are in `docs/task3/requirement-matrix.md`. R-021 and R-022 (blocked there because no
model and no Generator/Verifier existed) are re-assessed here.

Status values: **VERIFIED** = executed evidence exists; **PARTIAL** = works, with a measured weakness; **NOT MET** =
not achieved. Evidence names are test functions (see `docs/TEST_RESULTS.md`) or result files.

| ID | Requirement | Where | Status | Evidence | Note |
|---|---|---|---|---|---|
| R-021 | Router/Planner/Rewriter sensible with a real LLM | `kbai/agents/router.py`, `kbai/agents/planner.py`, `kbai/agents/query_rewriter.py` | PARTIAL | 14-case routing check: route 12/14, follow-up 14/14, complexity 14/14; evaluation runs | Ambiguity detection fails (0 of 3 evaluation questions clarified by either RAG system); q17 lost "graduate" in rewriting. |
| R-022 | Integration with real Generator/Verifier | `kbai/agents/generator.py`, `kbai/agents/verifier.py` | VERIFIED | `test_supervisor_with_real_generator_and_verifier`, `test_supervisor_routes_a_generator_insufficient_reply_into_a_bounded_search`; full evaluation runs | |
| T4-1 | Generator answers only from accepted evidence, cites it | `kbai/agents/generator.py`, `kbai/agents/citations.py` | VERIFIED | `test_generator_cites_only_accepted_chunks_and_maps_claims`, `test_rewrite_citations_*`, `test_split_claims_maps_markers_to_chunk_ids`; citation validity 1.00 (both RAG systems, run 2) | |
| T4-2 | Insufficient evidence is not presented as an answer | `kbai/agents/generator.py` | VERIFIED | `test_generator_insufficient_reply_requests_more_evidence_not_an_answer`, `test_insufficient_marker_is_recognised_anywhere_but_only_in_capitals` | |
| T4-3 | General-knowledge answers labelled, no citations | `kbai/agents/generator.py` | VERIFIED | `test_generator_general_answer_is_labeled_and_never_cites`, `test_verifier_general_answers` | |
| T4-4 | Verifier checks claims against passages; verdict pass / revise / retrieve_more | `kbai/agents/verifier.py` | VERIFIED (mechanism) / PARTIAL (quality) | `test_verifier_*` (9 tests) | The Verifier is the same 1.7B model; it passed the wrong-rate answer to q10. |
| T4-5 | Deterministic checks the model cannot overrule | `kbai/agents/verifier.py` | VERIFIED | `test_verifier_structural_problems_force_revision_without_a_model_call` | |
| T4-6 | Strict, bounded handling of malformed model JSON | `kbai/agents/agent_base.py` (`ask_checked`) and the five JSON agents | VERIFIED | `test_malformed_json_gets_one_repair_attempt_with_the_error_and_previous_reply`, `test_repair_is_bounded_and_failure_is_reported_not_hidden`, `test_grader_gets_one_repair_attempt_for_a_schema_violation`, `test_router_repairs_*`, `test_rewriter_retry_does_not_leak_state_*`, `test_planner_repair_is_bounded_*` | Real-model effect: failed agentic runs 4 -> 3 of 26. |
| T4-7 | Conversation memory with sessions, history, metadata | `kbai/service/memory.py` | VERIFIED | `test_sessions_are_isolated_and_history_is_trimmed`, `test_memory_*` | |
| T5-1 | Six-screen GUI with a real backend | `app.py`, `kbai/service/backend.py`, `kbai/gui/gui_helpers.py` | VERIFIED | `test_every_screen_renders_with_an_empty_knowledge_base`, `test_chat_flow_then_sources_and_activity`; six screenshots from the running app | |
| T5-2 | Upload / index / remove / rebuild with per-file outcomes | `kbai/service/backend.py`, `app.py` | VERIFIED | `test_add_files_reports_each_outcome_without_raising`, `test_remove_and_rebuild`, `test_stale_index_is_rebuilt_before_chat` | |
| T5-3 | Settings validated and persisted; chunk change rebuilds | `kbai/service/backend.py` | VERIFIED | `test_settings_validate_apply_and_persist`, `test_invalid_settings_are_rejected_and_nothing_changes`, `test_changing_chunking_rebuilds_the_index`, `test_settings_save_and_validation_error` | |
| T5-4 | Chat returns answered / clarification / insufficient / failed without raising | `kbai/service/backend.py` | VERIFIED | `test_chat_records_turns_sources_and_events`, `test_clarification_and_empty_questions`, `test_empty_knowledge_base_gives_a_clear_message` | |
| T5-5 | Agent activity, sources and claim mapping visible | `app.py`, `kbai/gui/gui_helpers.py` | VERIFIED | `test_source_rows_follow_citation_numbers_and_flag_missing`, `test_event_and_status_formatting` | Screenshots 03 and 04. |
| T5-6 | Evaluation of Direct LLM vs Traditional RAG vs Agentic RAG | `kbai/evaluation.py`, `run_evaluation.py` | VERIFIED | `test_three_systems_run_on_the_same_questions_and_summarize`, `test_one_broken_case_does_not_abort_the_evaluation`; `eval_results/latest.json` | Result: Agentic 0.57 vs Traditional 0.70 vs Direct 0.19. |
| T5-7 | Evaluation viewable in the GUI | `app.py` | VERIFIED | `test_evaluation_screen_runs_and_saves_a_small_evaluation`, `test_saved_results_are_displayed` | |
| A | >= 20 documents and >= 20 questions | `eval_data/` | VERIFIED | `test_dataset_files_are_valid_and_indexable`, `check_dataset.py`: 20 documents, 26 questions | Self-authored, fictional. |
| B | Metrics, examples, analysis | `kbai/evaluation.py`, `docs/EVALUATION.md`, `reports/Project_Report.pdf` | VERIFIED | `test_scoring_*`; results section 4 | Rule-based scoring, lexical faithfulness proxy. |
| C | QA and tests | `test_*.py` | VERIFIED | 305 tests pass | |
| D | Architecture and workflow diagrams, module/state/storage/config docs, screenshots, limitations, test results, three-mode comparison | `docs/` | VERIFIED | `ARCHITECTURE.md`, `docs/diagrams/`, `docs/screenshots/`, `KNOWN_LIMITATIONS.md`, `TEST_RESULTS.md`, `EVALUATION.md` | |
| Rule | No LangChain / LangGraph / CrewAI / AutoGen / LlamaIndex | whole repo | VERIFIED | `grep -riE "langchain|langgraph|crewai|autogen|llama_index|llamaindex" --include=*.py .` finds only documentation text | |
| Goal | Agentic RAG outperforms the baselines | — | **NOT MET** | `eval_results/latest.json` | Agentic is better than Direct LLM and has higher retrieval recall, but is below Traditional RAG on correctness and about 5.6x slower. |
