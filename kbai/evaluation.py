"""Evaluation: Direct LLM vs Traditional RAG vs Agentic RAG on the same questions and the same model.

Systems (all use the SAME LLM object and the SAME knowledge base / settings):
  direct_llm       prompt -> answer; no documents.
  traditional_rag  fixed pipeline: retrieve top-k (configured mode) -> Generator -> answer.
                   No routing, planning, reranking, grading, verification or retries.
  agentic_rag      the full Supervisor workflow.

Metrics (deterministic and documented; no model is used as a judge):
  correctness  answerable/multi-document/follow-up: fraction of the reference key facts present
               in the answer (a failed run scores 0; correct = all key facts present).
               unanswerable: 1 if the system abstained ("documents do not contain this"), else 0.
               ambiguous: 1 if the system asked a clarifying question, else 0.
  faithfulness citation_validity  = cited chunk IDs that exist in the KB (and, for Agentic RAG, were accepted evidence)
               claim_support      = cited sentences whose figures and most content words appear in the cited text
               source_precision   = cited documents that are expected sources
               retrieval_recall   = expected documents present in the evidence the system used
               These are N/A for Direct LLM and when a system gave no citations.
  efficiency   latency, LLM calls, prompt/completion tokens, agent calls, retrieval rounds.
claim_support is a lexical proxy, not a proof that a claim is true.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

from kbai.agents.citations import numbers_in, split_claims
from kbai.agents.generator import Generator
from kbai.retrieval.retriever import Retriever

SYSTEMS = ('direct_llm', 'traditional_rag', 'agentic_rag')
CATEGORIES = ('answerable', 'multi_document', 'follow_up', 'ambiguous', 'unanswerable')

ABSTAIN = re.compile(
    r"(do(es)? not (contain|have|include|provide|mention|say|specify)|don't (know|have)|do not know|"
    r"cannot (find|answer|determine|provide)|can't (find|answer)|no (relevant )?information|not (enough|sufficient) information|"
    r"not (found|available|mentioned|specified|covered|stated|provided|given|listed|included|addressed) in|unable to (find|answer|determine)|"
    r"insufficient|i('m| am) not sure|not aware)", re.IGNORECASE)
CLARIFY = re.compile(
    r"(could you (please )?(clarify|specify|tell|provide|be more)|can you (please )?(clarify|specify|tell|provide)|"
    r"please (clarify|specify|provide)|which (one|deadline|course|program|document|policy|type|kind)|"
    r"what (exactly )?do you mean|more (details|detail|context|specific)|need more (information|details))", re.IGNORECASE)
STOP_WORDS = set('the a an and or of to in on for with is are was were be by as at from that this it its their his her '
                 'your you i we they not no may must can will shall per each any all than then also if'.split())


# ---------------------------------------------------------------- dataset
def load_questions(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    questions = data['questions'] if isinstance(data, dict) else data
    required = {'id', 'category', 'question', 'history', 'reference_answer', 'key_facts', 'expected_sources',
                'expected_behavior'}
    for q in questions:
        missing = required - set(q)
        if missing:
            raise ValueError(f"Question {q.get('id')} is missing fields: {sorted(missing)}")
        if q['category'] not in CATEGORIES or q['expected_behavior'] not in ('answer', 'clarify', 'abstain'):
            raise ValueError(f"Question {q['id']} has an invalid category or expected_behavior.")
    return questions


def index_corpus(kb, folder):
    """Index every .txt/.pdf in `folder` that is not already indexed. Returns (indexed, skipped, failed)."""
    have = {d.name for d in kb.list_documents() if d.status == 'indexed'}
    indexed = skipped = 0
    failed = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in ('.txt', '.pdf'):
            continue
        if path.name in have:
            skipped += 1
            continue
        record = kb.add_file(path)
        if record.status == 'indexed':
            indexed += 1
        else:
            failed.append((path.name, record.error))
    return indexed, skipped, failed


# ---------------------------------------------------------------- text checks
def _norm(text):
    text = text.casefold().replace('’', "'")
    return re.sub(r'\s+', ' ', text)


def fact_present(answer, alternatives):
    plain = _norm(answer)
    compact = plain.replace(',', '')
    return any(_norm(a) in plain or _norm(a).replace(',', '') in compact for a in alternatives)


def key_fact_recall(answer, key_facts):
    if not key_facts:
        return None
    return sum(fact_present(answer, group) for group in key_facts) / len(key_facts)


def is_abstention(answer):
    return bool(ABSTAIN.search(answer or ''))


def is_clarification(answer):
    return bool(CLARIFY.search(answer or '')) or ('?' in (answer or '') and len((answer or '').split()) < 40)


def _content_words(text):
    return {w for w in re.findall(r'[^\W_]+', text.casefold()) if len(w) > 2 and w not in STOP_WORDS and not w.isdigit()}


def claim_supported(claim_text, passages):
    """Lexical proxy: every figure in the claim appears in the cited text and >= 50% of its content words do."""
    cited = ' '.join(passages)
    if not numbers_in(claim_text) <= numbers_in(cited):
        return False
    words = _content_words(claim_text)
    return not words or len(words & _content_words(cited)) / len(words) >= 0.5


# ---------------------------------------------------------------- the three systems
def _history_text(history):
    return '\n'.join(f"{m['role']}: {m['content']}" for m in history)


def run_direct(q, ctx):
    prompt = ('Answer the question briefly (1 to 4 sentences). If you do not know the answer or the question is too '
              'vague, say so or ask a clarifying question.\n'
              + (f"Conversation so far:\n{_history_text(q['history'])}\n" if q['history'] else '')
              + f"Question: {q['question']}\nAnswer:")
    answer = ctx['llm'](prompt).strip()
    return {'answer': answer, 'status': 'answered', 'citations': [], 'sources': [], 'claims': [],
            'evidence_ids': [], 'agent_calls': 1, 'retrieval_rounds': 0, 'error': None}


def run_traditional(q, ctx):
    retriever, config = Retriever(ctx['kb']), ctx['config']
    found = retriever.run({'query': q['question'], 'retrieval_mode': config.retrieval_mode, 'top_k': config.top_k})
    if found['status'] != 'ok':
        return {'answer': '', 'status': 'failed', 'citations': [], 'sources': [], 'claims': [], 'evidence_ids': [],
                'agent_calls': 1, 'retrieval_rounds': 1, 'error': found['error']}
    evidence = found['evidence']
    base = {'evidence_ids': [c['chunk_id'] for c in evidence], 'agent_calls': 2, 'retrieval_rounds': 1, 'error': None}
    if not evidence:
        return {**base, 'answer': 'The documents do not contain this information.', 'status': 'insufficient_evidence',
                'citations': [], 'sources': [], 'claims': []}
    generated = Generator(ctx['llm']).run({'query': q['question'], 'route': 'knowledge', 'accepted_evidence': evidence})
    if generated['status'] != 'ok':
        return {**base, 'answer': '', 'status': 'failed', 'citations': [], 'sources': [], 'claims': [],
                'error': generated['error']}
    if generated['needs_more_evidence']:
        return {**base, 'answer': 'The documents do not contain this information.', 'status': 'insufficient_evidence',
                'citations': [], 'sources': [], 'claims': []}
    by_id = {c['chunk_id']: c for c in evidence}
    return {**base, 'answer': generated['answer'], 'status': 'answered', 'citations': generated['citations'],
            'sources': [by_id[c] for c in generated['citations'] if c in by_id], 'claims': generated['claims']}


def run_agentic(q, ctx):
    result = ctx['supervisor'].run(q['question'], session_id='eval', history=q['history'])
    status = result['status']
    return {'answer': result['message'] or '', 'status': status, 'citations': result['citations'],
            'sources': result['sources'], 'claims': result['claims'],
            'evidence_ids': [a for att in result['retrieval_attempts'] for a in att['chunk_ids']],
            'agent_calls': result['counters']['agent_calls'], 'retrieval_rounds': result['counters']['retrieval_rounds'],
            'error': result['message'] if status == 'failed' else None, 'route': result['route'],
            'code': result['code'], 'events': result['events']}


RUNNERS = {'direct_llm': run_direct, 'traditional_rag': run_traditional, 'agentic_rag': run_agentic}


# ---------------------------------------------------------------- scoring
def score(q, run, kb, system):
    answer, status = run['answer'], run['status']
    abstained = status == 'insufficient_evidence' or (status == 'answered' and is_abstention(answer))
    clarified = status == 'clarification_needed' or (system != 'agentic_rag' and status == 'answered'
                                                     and not abstained and is_clarification(answer))
    if status == 'failed':
        abstained = clarified = False
    behavior = q['expected_behavior']
    recall = key_fact_recall(answer, q['key_facts']) if behavior == 'answer' else None
    if behavior == 'answer':
        value = 0.0 if status == 'failed' else recall
        correct = value == 1.0
    elif behavior == 'abstain':
        value = 1.0 if abstained else 0.0
        correct = bool(abstained)
    else:
        value = 1.0 if clarified else 0.0
        correct = bool(clarified)
    metrics = {'correctness': value, 'correct': correct, 'abstained': abstained, 'clarified': clarified,
               'fact_recall': recall, 'citation_validity': None, 'claim_support': None,
               'source_precision': None, 'retrieval_recall': None, 'cited': bool(run['citations'])}
    if system != 'direct_llm':
        allowed = set(run['evidence_ids']) if system == 'traditional_rag' else {c['chunk_id'] for c in run['sources']}
        cited = run['citations']
        if cited:
            valid = [c for c in cited if kb.chunk_exists(c) and (system == 'agentic_rag' or c in allowed)]
            metrics['citation_validity'] = len(valid) / len(cited)
            by_id = {c['chunk_id']: c for c in run['sources']}
            claims = [c for c in (run['claims'] or split_claims(answer, cited)) if c['chunk_ids']]
            if claims:
                ok = sum(claim_supported(c['text'], [by_id[i]['text'] for i in c['chunk_ids'] if i in by_id])
                         for c in claims)
                metrics['claim_support'] = ok / len(claims)
            docs = {by_id[c]['doc_name'] for c in cited if c in by_id}
            if q['expected_sources'] and docs:
                metrics['source_precision'] = len(docs & set(q['expected_sources'])) / len(docs)
        if q['expected_sources']:
            used = {kb.get_chunk(c)['doc_name'] for c in run['evidence_ids'] if kb.get_chunk(c)}
            metrics['retrieval_recall'] = len(used & set(q['expected_sources'])) / len(q['expected_sources'])
    return metrics


def evaluate(questions, ctx, systems=SYSTEMS, progress=None):
    """Run every system on every question. ctx: backend.evaluation_context(). Returns the results dict."""
    records, total, done = [], len(questions) * len(systems), 0
    for q in questions:
        for system in systems:
            ctx['llm'].reset_usage()
            start = time.perf_counter()
            try:
                run = RUNNERS[system](q, ctx)
            except Exception as exc:                      # one broken case must not abort the whole evaluation
                run = {'answer': '', 'status': 'failed', 'citations': [], 'sources': [], 'claims': [],
                       'evidence_ids': [], 'agent_calls': 0, 'retrieval_rounds': 0, 'error': f'{type(exc).__name__}: {exc}'}
            latency = time.perf_counter() - start
            records.append({'id': q['id'], 'category': q['category'], 'system': system, 'question': q['question'],
                            'expected_behavior': q['expected_behavior'], 'reference_answer': q['reference_answer'],
                            'run': {k: v for k, v in run.items() if k != 'events'},
                            'events': run.get('events', []),
                            'metrics': score(q, run, ctx['kb'], system),
                            'efficiency': {'latency_s': round(latency, 3), 'agent_calls': run['agent_calls'],
                                           'retrieval_rounds': run['retrieval_rounds'], **ctx['llm'].usage()}})
            done += 1
            if progress:
                progress(done, total, q['id'], system)
    return {'meta': {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'questions': len(questions),
                     'systems': list(systems), **ctx.get('settings', {})},
            'records': records, 'summary': summarize(records)}


def _mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 3) if values else None


def summarize(records):
    summary = {}
    for system in dict.fromkeys(r['system'] for r in records):
        rows = [r for r in records if r['system'] == system]
        entry = {'n': len(rows),
                 'correctness': _mean(r['metrics']['correctness'] for r in rows),
                 'by_category': {c: _mean(r['metrics']['correctness'] for r in rows if r['category'] == c)
                                 for c in CATEGORIES if any(r['category'] == c for r in rows)},
                 'failures': sum(r['run']['status'] == 'failed' for r in rows)}
        for key in ('citation_validity', 'claim_support', 'source_precision', 'retrieval_recall'):
            entry[key] = None if system == 'direct_llm' else _mean(r['metrics'][key] for r in rows)
        for key in ('latency_s', 'agent_calls', 'retrieval_rounds', 'llm_calls', 'prompt_tokens', 'completion_tokens'):
            entry['mean_' + key] = _mean(r['efficiency'][key] for r in rows)
        summary[system] = entry
    return summary


def failed_cases(results, limit=None):
    cases = [r for r in results['records'] if not r['metrics']['correct']]
    return cases[:limit] if limit else cases


def to_markdown(results):
    s, meta = results['summary'], results['meta']
    fmt = lambda v: 'N/A' if v is None else (f'{v:.2f}' if isinstance(v, float) else str(v))
    systems = list(s)
    lines = [f"# Evaluation results ({meta['created']})", '',
             f"Questions: {meta['questions']} | LLM: {meta.get('llm', '?')} | embedding: {meta.get('embedding_model', '?')} | "
             f"retrieval: {meta.get('retrieval_mode', '?')} top_k={meta.get('top_k', '?')}", '',
             '| Metric | ' + ' | '.join(systems) + ' |', '|---|' + '---|' * len(systems)]
    rows = [('Correctness (mean)', 'correctness')] + [(f'  - {c}', ('by_category', c)) for c in CATEGORIES] + [
        ('Citation validity', 'citation_validity'), ('Claim support (lexical proxy)', 'claim_support'),
        ('Source precision', 'source_precision'), ('Retrieval recall', 'retrieval_recall'),
        ('Failed runs', 'failures'), ('Latency s (mean)', 'mean_latency_s'), ('LLM calls (mean)', 'mean_llm_calls'),
        ('Agent calls (mean)', 'mean_agent_calls'), ('Retrieval rounds (mean)', 'mean_retrieval_rounds'),
        ('Prompt tokens (mean)', 'mean_prompt_tokens'), ('Completion tokens (mean)', 'mean_completion_tokens')]
    for label, key in rows:
        cells = []
        for system in systems:
            value = s[system]['by_category'].get(key[1]) if isinstance(key, tuple) else s[system][key]
            cells.append(fmt(value))
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Failed cases (first 10 per system)', '']
    for system in systems:
        lines.append(f'### {system}')
        for r in failed_cases({'records': [x for x in results['records'] if x['system'] == system]}, 10):
            lines.append(f"- **{r['id']}** ({r['category']}) {r['question']}  \n  expected: {r['reference_answer']}  \n"
                         f"  got ({r['run']['status']}): {r['run']['answer'][:300] or r['run']['error']}")
        lines.append('')
    return '\n'.join(lines)
