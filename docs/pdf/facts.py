"""Numbers for the PDFs come from the saved result files and from pytest collection - nothing is typed in by hand."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYS_LABEL = {'direct_llm': 'Direct LLM', 'traditional_rag': 'Traditional RAG', 'agentic_rag': 'Agentic RAG'}
SYSTEMS = tuple(SYS_LABEL)


def load_run(name):
    data = json.loads((ROOT / 'eval_results' / name).read_text(encoding='utf-8'))
    by = {}
    for r in data['records']:
        by.setdefault(r['id'], {})[r['system']] = r
    data['by_id'] = by
    return data


def fmt(v, digits=2):
    if v is None:
        return 'N/A'
    return f'{v:.{digits}f}' if isinstance(v, float) else str(v)


def summary_rows(run):
    s = run['summary']
    spec = [('Correctness (mean)', 'correctness', 2)] + [(f'   {c}', ('by_category', c), 2) for c in
                                                         ('answerable', 'multi_document', 'follow_up', 'ambiguous', 'unanswerable')] + [
        ('Citation validity', 'citation_validity', 2), ('Claim support (lexical proxy)', 'claim_support', 2),
        ('Source precision', 'source_precision', 2), ('Retrieval recall', 'retrieval_recall', 2),
        ('Failed runs (of 26)', 'failures', 0), ('Latency, mean s', 'mean_latency_s', 1), ('LLM calls, mean', 'mean_llm_calls', 1),
        ('Agent calls, mean', 'mean_agent_calls', 1), ('Retrieval rounds, mean', 'mean_retrieval_rounds', 2),
        ('Prompt tokens, mean', 'mean_prompt_tokens', 0), ('Completion tokens, mean', 'mean_completion_tokens', 0)]
    rows = []
    for label, key, digits in spec:
        row = [label]
        for system in SYSTEMS:
            v = s[system]['by_category'].get(key[1]) if isinstance(key, tuple) else s[system][key]
            row.append(fmt(v, digits))
        rows.append(row)
    return rows


def correct_flags(run, qid):
    return {s: bool(run['by_id'][qid][s]['metrics']['correct']) for s in SYSTEMS}


def tests_in(*files):
    """Number of tests pytest collects in the given files."""
    out = subprocess.run([sys.executable, '-m', 'pytest', '--collect-only', '-q', *files], cwd=ROOT, capture_output=True, text=True).stdout
    m = re.search(r'(\d+) tests? collected', out)
    if m:
        return int(m.group(1))
    return sum(1 for line in out.splitlines() if '::' in line)


def short(text, n=330):
    text = ' '.join((text or '').split())
    return text if len(text) <= n else text[:n].rstrip() + ' ...'


def token_totals(run, system):
    """[prompt tokens, completion tokens, LLM calls] summed over all questions of one system."""
    recs = [r['efficiency'] for r in run['records'] if r['system'] == system]
    return [sum(e['prompt_tokens'] for e in recs), sum(e['completion_tokens'] for e in recs), sum(e['llm_calls'] for e in recs)]


def pair_ids(run):
    """Question ids by who was right: Agentic only, Traditional only, both, neither."""
    out = {'agentic_only': [], 'traditional_only': [], 'both': [], 'neither': []}
    for q in run['by_id']:
        f = correct_flags(run, q)
        key = ('both' if f['traditional_rag'] else 'agentic_only') if f['agentic_rag'] else ('traditional_only' if f['traditional_rag'] else 'neither')
        out[key].append(q)
    return out


def outcome_label(record):
    run = record['run']
    return run['status'] + (f' / {run["code"]}' if run.get('code') and run['status'] != 'answered' else '')


def comparison_rows(a, b):
    """Metric rows with the three systems of run `a` followed by the three systems of run `b`."""
    rows = []
    for ra, rb in zip(summary_rows(a), summary_rows(b)):
        rows.append([ra[0]] + ra[1:] + rb[1:])
    return rows


def rescored_claim_support(run, system):
    """Mean claim_support recomputed from the saved answers with the CURRENT split_claims (offline, no model).

    The saved runs predate the fix for citations written after the full stop; for those answers the saved metric
    scored an empty sentence. Returns (saved_mean, recomputed_mean, ids_that_change).
    """
    sys.path.insert(0, str(ROOT))
    from kbai.agents.citations import split_claims
    from kbai.evaluation import claim_supported
    saved, new, changed = [], [], []
    for r in run['records']:
        if r['system'] != system or not r['run'].get('citations') or not r['run'].get('answer'):
            continue
        by = {c['chunk_id']: c for c in r['run']['sources']}
        claims = [c for c in split_claims(r['run']['answer'], r['run']['citations']) if c['chunk_ids']]
        value = (sum(claim_supported(c['text'], [by[i]['text'] for i in c['chunk_ids'] if i in by]) for c in claims) / len(claims)) if claims else None
        old = r['metrics']['claim_support']
        if old is not None:
            saved.append(old)
        if value is not None:
            new.append(value)
        if old is not None and value is not None and abs(old - value) > 1e-9:
            changed.append(r['id'])
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    return mean(saved), mean(new), changed
