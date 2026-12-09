"""Pure presentation helpers for the Streamlit GUI (no Streamlit import, so they are unit-testable)."""
from __future__ import annotations

import json
import re
from pathlib import Path

AGENT_LABELS = {'router': 'Router', 'planner': 'Planner', 'rewriter': 'Query Rewriter', 'retrieval': 'Retrieval',
                'reranker': 'Reranker', 'grader': 'Evidence Grader', 'generator': 'Generator', 'verifier': 'Verifier',
                'supervisor': 'Supervisor'}
STATUS_LABELS = {'answered': 'Answered', 'insufficient_evidence': 'Not enough evidence',
                 'clarification_needed': 'Clarification needed', 'failed': 'Failed'}
CITATION = re.compile(r'\[(\d+)\]')


def status_label(status):
    return STATUS_LABELS.get(status, str(status or 'Unknown'))


def agent_label(agent):
    return AGENT_LABELS.get(agent, str(agent).replace('_', ' ').title())


def event_rows(events):
    """One table row per Supervisor event (Agent Activity screen and the live progress feed)."""
    return [{'#': e.get('seq'), 'Agent': agent_label(e.get('agent')), 'Step': e.get('step'),
             'Attempt': e.get('attempt'), 'Status': e.get('status'),
             'Duration (ms)': round(e.get('duration_ms') or 0, 1), 'Summary': e.get('summary') or ''}
            for e in events or []]


def live_line(event):
    mark = 'OK' if event.get('status') == 'ok' else 'ERROR'
    return f"{agent_label(event.get('agent'))} · {event.get('step')} · {mark} · {event.get('summary') or ''}".strip()


def source_rows(sources, citations):
    """Cited sources numbered like the [n] markers in the answer text."""
    by_id = {s.get('chunk_id'): s for s in sources or []}
    rows = []
    for number, chunk_id in enumerate(citations or [], start=1):
        s = by_id.get(chunk_id)
        if s is None:
            rows.append({'ref': number, 'chunk_id': chunk_id, 'document': '(not found)', 'page': None,
                         'score': None, 'text': ''})
        else:
            rows.append({'ref': number, 'chunk_id': chunk_id, 'document': s.get('doc_name') or '',
                         'page': s.get('page'), 'score': s.get('score'), 'text': s.get('text') or ''})
    return rows


def claim_rows(claims, citations):
    """Claim -> supporting source numbers."""
    index = {chunk_id: n for n, chunk_id in enumerate(citations or [], start=1)}
    return [{'claim': c.get('text', ''), 'sources': ', '.join(f'[{index[i]}]' for i in c.get('chunk_ids', []) if i in index)
             or '(none)'} for c in claims or []]


def cited_numbers(answer):
    return sorted({int(n) for n in CITATION.findall(answer or '')})


def counters_rows(counters):
    labels = {'steps': 'Workflow steps', 'agent_calls': 'Agent calls', 'technical_retries': 'Technical retries',
              'retrieval_rounds': 'Retrieval rounds', 'retrieval_queries': 'Retrieval queries', 'revisions': 'Answer revisions'}
    return [{'Counter': labels[k], 'Value': counters.get(k)} for k in labels if k in (counters or {})]


def decision_rows(decisions):
    return [{'#': d.get('seq'), 'After event': d.get('after_event'), 'Decision': d.get('decision'),
             'Reason': d.get('reason')} for d in decisions or []]


def attempt_rows(attempts):
    rows = []
    for a in attempts or []:
        rows.append({'Query': a.get('query'), 'Mode': a.get('mode'), 'Top-k': a.get('top_k'),
                     'Results': a.get('num_results'), 'Status': a.get('status'), 'Error': a.get('error') or ''})
    return rows


def assistant_messages(messages):
    """[(index, message)] of assistant turns that carry workflow metadata, oldest first."""
    return [(i, m) for i, m in enumerate(messages or []) if m.get('role') == 'assistant' and m.get('meta')]


def question_before(messages, index):
    for j in range(index - 1, -1, -1):
        if messages[j].get('role') == 'user':
            return messages[j].get('content', '')
    return ''


def metric_table(summary):
    """Rows for the three-mode comparison table. None -> 'N/A' (e.g. citations for Direct LLM)."""
    systems = list(summary)
    spec = [('Correctness', 'correctness'), ('Citation validity', 'citation_validity'),
            ('Claim support (lexical proxy)', 'claim_support'), ('Source precision', 'source_precision'),
            ('Retrieval recall', 'retrieval_recall'), ('Failed runs', 'failures'),
            ('Latency (s, mean)', 'mean_latency_s'), ('LLM calls (mean)', 'mean_llm_calls'),
            ('Agent calls (mean)', 'mean_agent_calls'), ('Prompt tokens (mean)', 'mean_prompt_tokens'),
            ('Completion tokens (mean)', 'mean_completion_tokens')]
    rows = []
    for label, key in spec:
        row = {'Metric': label}
        for system in systems:
            value = summary[system].get(key)
            row[system] = 'N/A' if value is None else (round(value, 3) if isinstance(value, float) else value)
        rows.append(row)
    return rows


def category_table(summary):
    categories = []
    for s in summary.values():
        for c in s.get('by_category', {}):
            if c not in categories:
                categories.append(c)
    rows = []
    for c in categories:
        row = {'Category': c}
        for system, s in summary.items():
            value = s.get('by_category', {}).get(c)
            row[system] = 'N/A' if value is None else round(value, 3)
        rows.append(row)
    return rows


def load_results(path):
    """Saved evaluation JSON, or None if absent / unreadable / malformed (never raises)."""
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not {'meta', 'records', 'summary'} <= set(data):
        return None
    return data


def compare_cases(results, question_id):
    """The three systems' records for one question (for the side-by-side example view)."""
    return {r['system']: r for r in results['records'] if r['id'] == question_id}


def disagreement_ids(results):
    """Question ids where the systems did not all get the same correctness (the interesting examples)."""
    verdicts = {}
    for r in results['records']:
        verdicts.setdefault(r['id'], set()).add(bool(r['metrics']['correct']))
    return [qid for qid, v in verdicts.items() if len(v) > 1]
