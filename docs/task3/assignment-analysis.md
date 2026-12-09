# Task 3 — Intelligent Agents & Orchestration: Assignment Analysis

Sources: `Agentic_RAG_Project_Task_Guide.pdf` (Task 3, workflow table, rules, QA section), `docs/handoffs/TASK2_HANDOFF.md`
(agent interface, evidence format), and the existing Task 1/2 code. The original `KBAI_Final_Project.pdf`
was **not supplied**; the guide is treated as the authoritative restatement.

**Mode:** Fix and finish (default) — implement missing Task 3 components, verify, document.
**Language/toolchain:** Python 3.13 (container) / PowerShell on the team's Windows machines; pytest; NumPy only for
Task 2. No LangChain/LangGraph/CrewAI/AutoGen/LlamaIndex (forbidden).

## Objective
Build the decision layer that selects the next agent at runtime so a general question, a knowledge question, a
complex question and a failed retrieval do not follow one fixed sequence.

## Explicit requirements (from the guide)

| ID | Requirement |
|---|---|
| R-001 | Shared BaseAgent-style interface `run(state) -> result`. |
| R-002 | Shared state schema: user request, session context, subquestions, retrieval attempts, evidence, decisions, errors, execution events. |
| R-003 | Supervisor owns shared state; chooses next agent or stops; enforces retry limits; handles failures; records events. |
| R-004 | Router classifies general / knowledge-based / clarification-required; returns route + short decision summary. |
| R-005 | Planner identifies simple vs complex; for complex creates subquestions and a retrieval plan. |
| R-006 | Query Rewriter resolves follow-up references and reformulates failed/ambiguous searches without repeating identical queries. |
| R-007 | Custom callable-tool registry (incl. retrieval) with parameter validation and structured results/errors. |
| R-008 | Validate any LLM-produced JSON before passing it to another agent. |
| R-009 | Agents independent and testable; no hard-coded example outputs. |
| R-010 | Bounded retries and explicit stopping conditions; no endless loop. |
| R-011 | Unit tests for each agent and key workflow transitions. |
| R-012 | DoD: clarification request is returned to the user and the run stops. |
| R-013 | DoD: general question bypasses retrieval → Generator → Verifier, labelled general knowledge, no invented citations. |
| R-014 | DoD: complex knowledge question split into subquestions and searched with an explicit plan. |
| R-015 | DoD: failed/ambiguous search rewritten without repeating the same query. |
| R-016 | DoD: insufficient evidence → bounded retry or clear stop. |
| R-017 | DoD: Supervisor records which agents ran, order, decisions, failures, retry counts. |
| R-018 | Verification fails: missing evidence → retrieve again; misused evidence → Generator revision (Supervisor routes). |
| R-019 | Finish: verified → answer + sources; limits reached → explicit insufficient-evidence or failure message. |
| R-020 | Handoff: events + decision summaries consumable by Task 5 (no private chain-of-thought). |

## Inferred implementation choices (not mandated)
- Root-level modules to match Task 2 layout; duck-typed agents (`run(dict) -> dict`, `status` ok/error).
- Router additionally returns `is_follow_up`, `complexity`, `clarification_question`; Planner runs only when the Router says `complex`.
- Generator/Verifier (Task 4) are injected; their proposed contracts are in `docs/handoffs/TASK3_HANDOFF.md`.
- Same `llm(prompt: str) -> str` adapter as the Grader.

## Constraints & rules carried over from Task 2 handoff
- Supervisor distinguishes `status='error'` (technical) from `sufficient=False` (valid evidence decision).
- Retain valid previous candidates on retry; re-grade combined evidence; bound retries.
- Do not generate a document-grounded answer from failed/insufficient evidence.
- Search each subquestion separately; send full question + subquestions to Reranker and Grader.
- Do not mutate the supplied state in agents; treat document/user text as untrusted.

## Ambiguities / assumptions
1. No Task 4 code exists → Generator/Verifier contracts are **proposed**; tests use doubles.
2. Conversation history is supplied by the caller (Task 4 memory); Supervisor does not store sessions.
3. "Planner (when complex)" is implemented as Router `complexity` hint → Supervisor skips the Planner for simple questions.
4. Real-LLM behaviour of Router/Planner/Rewriter cannot be measured here (no model available offline); only structure validation is tested.
