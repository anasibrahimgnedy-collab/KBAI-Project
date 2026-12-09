"""Offline demonstration of the Supervisor's conditional workflow.

NOT a quality test: the LLM, Generator and Verifier below are small rule-based
stand-ins (Task 4 does not exist yet and no model is loaded). They exist only to
show which agents the Supervisor runs, in which order, for different requests.
Replace `demo_llm` with the team's shared LLM adapter and the two Task 4 agents
with the real Generator and Verifier.

    python examples/demo_orchestration.py
"""
import json
import re
from tempfile import TemporaryDirectory

import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # run from anywhere: make `kbai` importable
from kbai.kb import KnowledgeBase, create_embedder
from kbai.retrieval.reranker import Reranker
from kbai.orchestration.supervisor import build_supervisor

DOCUMENTS = {
    'library_loans.txt': 'Undergraduate students may borrow library books for 14 calendar days.',
    'library_fees.txt': 'Overdue library books incur a late fee of 2 credits per day.',
    'lab_access.txt': 'The computer laboratory is open from 9 AM to 5 PM on weekdays.',
}
STOP = {'the', 'a', 'an', 'is', 'are', 'what', 'how', 'of', 'to', 'for', 'and', 'can', 'may', 'in', 'on', 'much', 'long'}


def words(text):
    return {w for w in re.findall(r'\w+', text.casefold()) if w not in STOP and len(w) > 2}


def demo_llm(prompt):
    """Rule-based stand-in for the shared LLM (routing, planning, rewriting, grading)."""
    data = json.loads(prompt.split('\nData:\n', 1)[1])
    corpus = words(' '.join(DOCUMENTS.values()))
    if 'route the latest user message' in prompt:
        msg = data['message']
        if len(msg.split()) < 3:
            return json.dumps({'route': 'clarify', 'clarification_question': 'Could you give more detail?'})
        route = 'knowledge' if words(msg) & corpus else 'general'
        return json.dumps({'route': route, 'summary': f'Question matches {route} content.',
                           'complexity': 'complex' if ' and ' in msg else 'simple'})
    if 'planning component' in prompt:
        subs = [s.strip().capitalize() + '?' for s in re.split(r'\band\b', data['question'].rstrip('?')) if s.strip()]
        return json.dumps({'complexity': 'complex', 'subquestions': subs, 'summary': 'Split on "and".',
                           'retrieval_plan': [{'subquestion': s, 'query': s} for s in subs]})
    if 'search did not find' in prompt:
        return json.dumps({'queries': [], 'summary': 'No further wording found.'})
    out = []
    for item in data['subquestions']:                      # grader
        ids = [c['chunk_id'] for c in data['evidence'] if len(words(item['question']) & words(c['text'])) >= 3]
        out.append({'id': item['id'], 'covered': bool(ids), 'chunk_ids': ids,
                    'missing_information': '' if ids else 'No passage answers: ' + item['question']})
    return json.dumps({'assessments': out})


class DemoGenerator:                                       # placeholder for Task 4
    def run(self, state):
        if state['route'] == 'general':
            return {'status': 'ok', 'answer': '[General knowledge, not from the documents] ...',
                    'citations': [], 'grounded': False, 'error': None}
        ev = state['accepted_evidence']
        return {'status': 'ok', 'answer': ' '.join(f"{c['text']} [{c['chunk_id']}]" for c in ev),
                'citations': [c['chunk_id'] for c in ev], 'grounded': True, 'error': None}


class DemoVerifier:                                        # placeholder for Task 4
    def run(self, state):
        return {'status': 'ok', 'verdict': 'pass', 'reason': 'Demo verifier accepts.', 'error': None}


def overlap_scorer(pairs):
    return [float(len(words(q) & words(t))) for q, t in pairs]


def show(question, result):
    print('\n' + '=' * 78 + f'\nQUESTION: {question}')
    print(f"STATUS: {result['status']} ({result['code']}) | route={result['route']} | "
          f"{result['duration_ms']:.1f} ms")
    for e in result['events']:
        print(f"  {e['seq']:>2}. {e['agent']:<10} {e['status']:<5} {e['duration_ms']:>7.2f} ms  {e['summary']}")
    print('  decisions:', ', '.join(d['decision'] for d in result['decisions']))
    print('  counters :', {k: v for k, v in result['counters'].items() if k != 'calls_by_agent'})
    print('MESSAGE:', result['message'])


def main():
    with TemporaryDirectory(prefix='task3_demo_') as folder:
        kb = KnowledgeBase(folder, embedder=create_embedder('hash'))
        for name, text in DOCUMENTS.items():
            kb.add_document(name, text.encode())
        supervisor = build_supervisor(kb, demo_llm, DemoGenerator(), DemoVerifier(),
                                      reranker=Reranker(scorer=overlap_scorer))
        for question in ['Explain photosynthesis please',
                         'Help',
                         'How long may undergraduate students borrow library books?',
                         'How long may students borrow library books and what is the overdue late fee?',
                         'How long may students borrow library books and what is the cost of a parking permit?']:
            show(question, supervisor.run(question, session_id='demo'))
    print('\nDemo components are rule-based stand-ins; they do not measure real-model behaviour.')


if __name__ == '__main__':
    main()
