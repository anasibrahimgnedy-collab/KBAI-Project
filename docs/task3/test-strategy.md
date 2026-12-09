# Test Strategy (Task 3)

Framework: pytest (the project's existing choice). No Git, no autograder, no sample I/O in the package.
Run: `python -m pytest tests/test_kb.py tests/test_retriever.py tests/test_evidence.py tests/test_tool_registry.py tests/test_agents.py tests/test_supervisor.py -v`

| Layer | Mechanism | Covers |
|---|---|---|
| Unit — validation | `ScriptedLLM` returns fixed JSON/prose; assertions on result fields and `status='error'` | R-004a/005a/006a/008 |
| Unit — registry | direct `ToolRegistry.call` incl. real `retrieve` tool on a hash-embedder KB | R-007 |
| Workflow | `Stub` agents (scripted, record deep-copied inputs) + `Fake` retriever behind the real registry | R-003, R-010, R-012–R-019 |
| Transition table | `decide()` on hand-built `SharedState` (pure function) | R-003 |
| Integration | real `Retriever`, `Reranker(scorer=…)`, `Grader`, real `KnowledgeBase` (hash embedder), data-driven LLM double | R-001, R-009, R-011 |
| Test strength | 15 deliberately injected Supervisor bugs run against the suite | confidence in the above |
| Manual | `python examples/demo_orchestration.py` (rule-based stand-ins) | readability of events |

Edge cases covered: empty/oversized/non-string question, invalid history/settings, malformed and crashing agents, `None`/list results,
agent mutating its input, failing UI listener, numpy scores in results, stale index, empty knowledge base, empty retrieval,
repeated/paraphrased queries, exhausted retrieval modes, unlimited revision/retrieve-more requests, global step cap, session isolation.

Not testable here (see `final-verification.md`): real-LLM behaviour, real embedding/cross-encoder models (sentence-transformers not installed),
Streamlit GUI, Task 4 agents, Python 3.10 execution (other interpreters lack numpy; syntax/import checked on 3.11 and 3.12 only).
