# Test results

Executed on 2026-12-10 in the project's working copy (Python 3.13, numpy 2.5.3, pandas 3.0.5, pypdf 6.17.0, torch 2.15.0 CPU,
transformers 5.27.0, sentence-transformers 6.3.0, streamlit 1.68.0, pytest 9.1.1).

```
python -m pytest -q          # pytest.ini also collects tests/test_kb.py
307 passed in 5.1 s
```

| Task | Files | Tests | Result |
|---|---|---|---|
| 1 Knowledge base | `tests/test_kb.py` | 7 | passed |
| 2 Retrieval and evidence | `tests/test_retriever.py`, `tests/test_evidence.py` | 14 + 30 = 44 | passed |
| 3 Agents and orchestration | `tests/test_tool_registry.py`, `tests/test_agents.py`, `tests/test_supervisor.py` | 16 + 76 + 72 = 164 | passed |
| 4 Generation, verification, memory | `tests/test_task4.py` | 51 | passed |
| 5 Backend, GUI, evaluation | `tests/test_backend_eval.py`, `tests/test_gui.py` | 30 + 11 = 41 | passed |
| **Total** | | **307** | **all passed** |

## What the tests establish

They are offline and deterministic: a hashing embedder, scripted model doubles (valid, malformed and hostile replies)
and, for the GUI, Streamlit's headless `AppTest`. They show that the code follows its specification, including the
failure paths: invalid JSON, schema violations, repair attempts, retry and revision limits, a failing event listener,
stale or empty indexes, invalid settings, a broken evaluation case, duplicate and empty uploads, session isolation.
Some tests were checked by mutation (a deliberately broken Supervisor, rewriter state leak and abstention detector were
confirmed to fail the tests).

## What they do not establish

They do not measure answer quality with a real model. That is measured by the evaluation (`docs/EVALUATION.md`):
two smoke runs and two full runs (26 questions x 3 systems) with Qwen3-1.7B, a third full run with Claude Haiku 5.5 through the API (the two `anthropic` backend tests use a fake client and need no key), all-MiniLM-L6-v2 and the MiniLM
cross-encoder, plus a 14-case routing check (route 12/14, follow-up detection 14/14, complexity 14/14 after one prompt
revision; the first prompt scored route 7/14). The GUI screenshots in `docs/screenshots/` were captured from the running
application on the real models.

## Other checks run

* `python eval_data/check_dataset.py`: ALL CHECKS PASSED (20 documents, 26 questions, expected sources exist, the
  unanswerable questions have no keyword hits in the corpus).
* `python docs/diagrams/make_diagrams.py` and `svg_to_png.js`: both diagrams render.
* `python docs/pdf/build_pdfs.py`: builds the six PDFs in `reports/` from the result files and pytest collection.
