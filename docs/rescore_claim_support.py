"""Recompute the claim_support metric of the saved runs with the current split_claims (offline, no model, saved files untouched).

    python docs/rescore_claim_support.py

Why: the saved runs were made before split_claims was fixed for citations written after the full stop ("... 21 days. [1]").
For such answers the metric scored an empty sentence instead of the real one (EVALUATION.md, 'Correction').
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'pdf'))
from facts import SYS_LABEL, load_run, rescored_claim_support  # noqa: E402

RUNS = [('Qwen3-1.7B (run 2)', 'latest.json'), ('Claude Haiku 5.5 (run 3)', 'claude-haiku-5-5/latest.json')]

print('| Run | System | saved | recomputed | records that change |\n|---|---|---|---|---|')
for label, name in RUNS:
    run = load_run(name)
    for system in ('traditional_rag', 'agentic_rag'):
        saved, new, changed = rescored_claim_support(run, system)
        print(f'| {label} | {SYS_LABEL[system]} | {saved:.2f} | {new:.2f} | {", ".join(changed) or "-"} |')
