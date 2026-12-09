# Task 2 — Retrieval & Evidence Processing

## Files and execution

Place the six Python files from this package at the project root, alongside `examples/kb_screen.py` and the `kbai/kb/` package. Keep Task 1's files unchanged. No new runtime dependencies are required beyond Task 1's requirements. The optional model demo additionally uses PyTorch and Transformers (dependencies of sentence-transformers).

```powershell
python -m pip install -r requirements.txt
python -m pytest tests/test_kb.py tests/test_retriever.py tests/test_evidence.py -v
python examples/demo_retrieval.py --grade
```

The unit tests use a hashing embedder and injected model doubles; the demo uses four fictional documents in a temporary index, the real MiniLM embedding model, the real cross-encoder and an optional temporary Qwen3-0.6B LLM. It does not modify the team's index. The demo prints expected and actual coverage and accepted source-set matches. Qwen is a demo choice, not a production dependency or team model requirement.

## Agent interface (for Task 3)

Each agent has `run(state: dict) -> dict`. Instantiate once and reuse models across requests. Agents return results without mutating the supplied state. The Supervisor owns shared state, retries, agent execution events and stopping conditions. This is a proposed interface until the team agrees on the common BaseAgent/state schema; adapt the wrapper, not the algorithms, if the team's schema differs.

| Agent | Required state keys | Optional state keys (defaults) | Result fields |
|---|---|---|---|
| `Retriever(kb)` | `query` (string) | `retrieval_mode` (`hybrid`), `top_k` (5) | `status`, `query`, `mode`, `evidence`, `error` (query/mode present on success) |
| `Reranker()` | `query`, `evidence` | `subquestions` (None), `rerank_top_n` (5), `context_budget` (6000 characters) | `status`, `evidence`, `context_chars`, `error` |
| `Grader(llm)` | `query`, `evidence` | `subquestions` (None) | `status`, `sufficient`, `assessments`, `accepted_evidence`, `missing_information`, `missing_subquestions`, `error` |

`subquestions` is a list of nonempty strings. None or [] means use the original query. Exact repeated questions are removed. Retriever searches one query per call; the Supervisor should search each planned subquestion, merge results by chunk ID, and send the full question and subquestion list to Reranker and Grader. The following illustrates a single retrieval pass, not a replacement Supervisor:

```python
from retriever import Retriever
from reranker import Reranker
from grader import Grader

# kb: the SAME KnowledgeBase instance used by the application.
# shared_llm: callable accepting a prompt string and returning a response string.
retriever = Retriever(kb)
reranker = Reranker()
grader = Grader(shared_llm)


def retrieval_pass(query, subquestions=None, mode='hybrid', top_k=5,
                   top_n=5, context_budget=6000):
    state = {'query': query, 'subquestions': subquestions or []}
    candidates = {}
    for q in state['subquestions'] or [query]:
        result = retriever.run({'query': q, 'retrieval_mode': mode,
                                'top_k': top_k})
        if result['status'] != 'ok':
            return result
        for chunk in result['evidence']:
            candidates.setdefault(chunk['chunk_id'], chunk)
    ranked = reranker.run({**state, 'evidence': list(candidates.values()),
                           'rerank_top_n': top_n, 'context_budget': context_budget})
    if ranked['status'] != 'ok':
        return ranked
    return grader.run({**state, 'evidence': ranked['evidence']})
```

Supervisor must distinguish `status='error'` from successful grading with `sufficient=False`. The former is a technical/model-output failure; the latter is a valid evidence decision. On insufficient evidence, use `missing_subquestions` and `missing_information` to guide the next search; retain valid previous candidates if retrying so previously covered subquestions are not lost. Bound the number of retries, and re-grade combined evidence before generation. Do not generate a fully document-grounded answer from a failed or insufficient result. The final abstention/revision policy is owned by the Supervisor and Generator/Verifier.

## Evidence format (for Tasks 3, 4 and 5)

Each chunk retains Task 1's `chunk_id`, `doc_id`, `doc_name`, `text`, `page`, `pages`, `chunk_index`, `char_start`, `char_end`. For TXT, `page` can be None and `pages` empty. `score` is the retrieval score. Hybrid results also include `semantic_score` and `keyword_score` (None if absent from that ranking). Reranked chunks additionally include `rerank_score` and `subquestion_scores` (mapping of question strings to scores). Scores across methods are not comparable, and reranking scores are not probabilities.

Each Grader assessment contains `subquestion`, `covered`, `chunk_ids`, `missing_information`. `accepted_evidence` contains only supplied chunks whose IDs the grader selected (possibly partial evidence if insufficient). `sufficient=True` means the grader judged all subquestions covered, not that the final answer is guaranteed true. JSON structure and citation membership are validated; final claim correctness remains the Verifier's responsibility. Use accepted chunk text and metadata for the Generator and citations; never invent document IDs. Preserve cited excerpts in chat/session records: rebuilding or deleting documents can change or invalidate live chunk references.

## Design decisions and dependencies

- Semantic retrieval calls the existing `kb.semantic_search` so the query and index use the same embedding model. The Retriever checks `needs_rebuild` and indexed chunk count before searching. It cannot detect every index corruption or a falsely labeled mixed-model index. Task 1 must enforce index rebuilding before mutating or searching a stale index; coordinate with Task 5 to avoid index changes during a retrieval pass.
- Keyword search: case-insensitive Unicode word tokenization, raw term frequency, smoothed IDF, cosine similarity. It computes TF-IDF over current chunks at query time, so additions/deletions require no separate keyword index. No stemming or language-specific segmentation. This is appropriate for a small corpus; benchmark larger datasets before optimizing.
- Hybrid search: manually implemented reciprocal rank fusion, rank constant 60, candidate depth 2 × Top-K per search mode. Nonpositive semantic matches are excluded from fusion, while standalone semantic search preserves Task 1's cosine Top-K behavior. None of these scores establishes answerability.
- Reranking: default `cross-encoder/ms-marco-MiniLM-L6-v2` evaluates each question–passage pair. Maximum subquestion score determines final order. For multiple questions, reserve a feasible candidate per subquestion when possible before filling remaining slots. This is a heuristic, not a guarantee of coverage; earlier questions may consume the budget. Duplicate IDs and case/whitespace-normalized identical text are removed. Near-duplicate overlapping text may remain.
- Context: default 6000 characters of selected evidence text (not tokens and not total prompt size). Whole chunks only; chunks exceeding the remaining budget are skipped. Choose `top_k`, `rerank_top_n` and budget in consultation with the Supervisor and model owner. Account for prompt overhead, history, tokenizer limits and generation tokens separately. The cross-encoder can truncate long inputs; coordinate chunk size with Task 1.
- Grader: uses an injected `llm(prompt: str) -> str` adapter. Prefer the team's shared LLM backend with structured JSON output. Malformed responses return an error; no invented answer and no hidden retry loop. Minor empty citation placeholders on uncovered questions are normalized, but unknown nonempty citations are rejected. Valid JSON is not proof of semantic correctness. Treat document text as untrusted; prompt instructions are not a complete prompt-injection defense.
- Default MiniLM embedding and reranking models are English-oriented. For non-English corpora, agree on language-appropriate models and rebuild the index before use; reranker model name is configurable. No model is trained from scratch.
- No LangChain, LangGraph or prohibited orchestration frameworks; retrieval fusion and evidence handling implemented directly.

## Test status and remaining team work

- 51 combined automated tests passed in the audit environment (7 Task 1, 14 Retriever, 30 Reranker/Grader). Tests use model doubles, not real model accuracy claims.
- Earlier Windows run: real embedding and cross-encoder loaded and correctly ranked the relevant passages in four fictional demo cases. Original grader returned valid correct coverage in 3/4 cases, with one invalid empty citation placeholder. The placeholder handling was fixed; user confirmed 44 unit tests passed before the final audit. The final real-model demo must be rerun to confirm coverage and citation-set matches after the changes.
- The 20 meaningful documents and 20 reference questions are shared project requirements. Once available, index them with Task 1, measure retrieval/evidence quality and adjust settings if necessary. Four fictional demo documents do not count as that final dataset.
- Task 3: confirm agent state schema, subquestion handling, retry policy and shared LLM adapter.
- Task 4: confirm citation/evidence format, total model context budget, final verification and conversation history.
- Task 5: connect retrieval mode and Top-K controls, record real execution events, perform integrated evaluation with the same test questions and LLM configuration across Direct LLM, Traditional RAG and Agentic RAG.
