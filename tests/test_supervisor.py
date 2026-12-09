"""Supervisor workflow tests. Agents are scripted doubles so each transition is deterministic."""
import copy
import itertools
import json

import numpy as np
import pytest

from kbai.kb import KnowledgeBase, create_embedder
from kbai.retrieval.reranker import Reranker
from kbai.orchestration.shared_state import OrchestratorConfig, SharedState
from kbai.orchestration.supervisor import Supervisor, build_supervisor
from kbai.orchestration.tool_registry import build_retrieval_registry

ERR = {'status': 'error', 'error': 'boom'}


# ---------------------------------------------------------------- doubles and builders
class Stub:
    """Scripted agent: returns results in order (the last one repeats); records deep-copied inputs."""

    def __init__(self, *results):
        self.results, self.calls = list(results), []

    def run(self, state):
        self.calls.append(copy.deepcopy(state))
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if callable(result):
            result = result(state)
        if isinstance(result, Exception):
            raise result
        return result


def chunk(cid, text=None, doc='doc.txt', page=1, score=0.5):
    return {'chunk_id': cid, 'doc_id': 'd-' + cid, 'doc_name': doc, 'page': page, 'pages': [page],
            'chunk_index': 0, 'char_start': 0, 'char_end': 10, 'text': text or f'Text of {cid}.',
            'score': score}


def route(r='knowledge', follow=False, complexity='simple', question=''):
    return {'status': 'ok', 'route': r, 'summary': f'{r} route', 'is_follow_up': follow,
            'complexity': complexity, 'clarification_question': question, 'error': None}


def found(*chunks):
    return {'status': 'ok', 'query': 'q', 'mode': 'hybrid', 'evidence': list(chunks), 'error': None}


def pass_through(state):
    evidence = state['evidence'][:state.get('rerank_top_n', 5)]
    return {'status': 'ok', 'evidence': evidence, 'context_chars': 0, 'error': None}


def graded(accepted, missing_sub=(), missing_info=()):
    return {'status': 'ok', 'sufficient': not missing_sub, 'assessments': [],
            'accepted_evidence': list(accepted), 'missing_information': list(missing_info),
            'missing_subquestions': list(missing_sub), 'error': None}


def generated(text='The answer.', citations=('c1',), grounded=True):
    return {'status': 'ok', 'answer': text, 'citations': list(citations), 'grounded': grounded, 'error': None}


def verdict(v='pass', reason='', missing=None):
    return {'status': 'ok', 'verdict': v, 'reason': reason, 'missing_information': missing, 'error': None}


def no_queries():
    return {'status': 'ok', 'queries': [], 'dropped': [], 'exhausted': True, 'summary': ''}


def new_queries(*texts):
    return {'status': 'ok', 'queries': [{'subquestion': None, 'query': t} for t in texts],
            'dropped': [], 'exhausted': not texts, 'summary': 'rewritten'}


class Fake:
    """Retriever double used through the real ToolRegistry."""

    def __init__(self, by_query=None, default=None):
        self.by_query, self.default, self.calls = by_query or {}, default, []

    def run(self, state):
        self.calls.append(copy.deepcopy(state))
        result = self.by_query.get(state['query'], self.default)
        if result is None:
            result = found()
        return result(state) if callable(result) else result


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.005
        return self.t


def make(router=None, planner=None, rewriter=None, retriever=None, reranker=None, grader=None,
         generator=None, verifier=None, config=None, kb=None, clock=None):
    agents = {'router': router or Stub(route()),
              'planner': planner or Stub(ERR),
              'rewriter': rewriter or Stub(ERR),
              'reranker': reranker or Stub(pass_through),
              'grader': grader or Stub(graded([chunk('c1')])),
              'generator': generator or Stub(generated()),
              'verifier': verifier or Stub(verdict())}
    retriever = retriever or Fake(default=found(chunk('c1')))
    supervisor = Supervisor(agents, build_retrieval_registry(retriever), kb=kb,
                            config=config, clock=clock or Clock())
    return supervisor, agents, retriever


def order(result):
    return [e['agent'] for e in result['events']]


def decisions(result):
    return [d['decision'] for d in result['decisions']]


# ---------------------------------------------------------------- required workflow cases
def test_clarification_is_returned_and_run_stops():
    sup, agents, retriever = make(router=Stub(route('clarify', question='Which course do you mean?')))
    result = sup.run('What about the exam?')
    assert result['status'] == 'clarification_needed' and result['message'] == 'Which course do you mean?'
    assert order(result) == ['router'] and retriever.calls == []
    assert agents['generator'].calls == [] and result['answer'] is None


@pytest.mark.parametrize('question', ['', '   ', None, 5, 'x' * 2001])
def test_invalid_question_stops_without_calling_agents(question):
    sup, agents, retriever = make()
    result = sup.run(question)
    assert result['status'] == 'clarification_needed' and result['events'] == []
    assert all(a.calls == [] for a in agents.values()) and retriever.calls == []


def test_general_question_bypasses_retrieval():
    sup, agents, retriever = make(router=Stub(route('general')),
                                  generator=Stub(generated('A vector has magnitude.', [], grounded=False)))
    result = sup.run('What is a vector?')
    assert order(result) == ['router', 'generator', 'verifier']
    assert retriever.calls == [] and agents['reranker'].calls == [] and agents['grader'].calls == []
    assert result['status'] == 'answered' and result['grounded'] is False
    assert result['citations'] == [] and result['sources'] == []
    assert agents['generator'].calls[0]['route'] == 'general'
    assert agents['generator'].calls[0]['accepted_evidence'] == []


def test_general_answer_with_document_citations_is_never_accepted():
    sup, agents, _ = make(router=Stub(route('general')),
                          generator=Stub(generated('x', ['invented-1'], grounded=False),
                                         generated('Fixed.', [], grounded=False)))
    result = sup.run('What is a vector?')
    assert result['status'] == 'answered' and result['answer'] == 'Fixed.'
    assert len(agents['verifier'].calls) == 1          # the invented citation never reached the Verifier
    assert 'cite no documents' in agents['generator'].calls[1]['feedback']
    assert decisions(result).count('verdict_revise') == 1
    mislabeled = make(router=Stub(route('general')), generator=Stub(generated('x', [], grounded=True)),
                      config=OrchestratorConfig(max_revisions=0))[0].run('q')
    assert mislabeled['status'] == 'failed' and mislabeled['code'] == 'revision_limit'


def test_simple_knowledge_question_skips_planner_and_cites_accepted_evidence():
    evidence = chunk('c1', 'Books may be borrowed for 14 days.', doc='loans.pdf', page=3)
    sup, agents, retriever = make(retriever=Fake(default=found(evidence)),
                                  grader=Stub(graded([evidence])),
                                  generator=Stub(generated('14 days.', ['c1'])))
    result = sup.run('How long can I borrow a book?')
    assert order(result) == ['router', 'retriever', 'reranker', 'grader', 'generator', 'verifier']
    assert agents['planner'].calls == [] and 'planner_skipped' in decisions(result)
    assert result['status'] == 'answered' and result['answer'] == '14 days.' and result['grounded']
    assert [(s['chunk_id'], s['doc_name'], s['page']) for s in result['sources']] == [('c1', 'loans.pdf', 3)]
    assert result['sources'][0]['text'] == 'Books may be borrowed for 14 days.'
    assert retriever.calls == [{'query': 'How long can I borrow a book?', 'retrieval_mode': 'hybrid', 'top_k': 5}]
    assert result['message'] == '14 days.'


def test_complex_question_is_split_and_searched_with_the_plan():
    plan = {'status': 'ok', 'complexity': 'complex', 'summary': 'two parts',
            'subquestions': ['Loan period?', 'Overdue fee?'],
            'retrieval_plan': [{'subquestion': 'Loan period?', 'query': 'loan period days'},
                               {'subquestion': 'Overdue fee?', 'query': 'overdue fee per day'}], 'error': None}
    c1, c2 = chunk('c1'), chunk('c2')
    retriever = Fake({'loan period days': found(c1), 'overdue fee per day': found(c2)})
    sup, agents, _ = make(router=Stub(route(complexity='complex')), planner=Stub(plan), retriever=retriever,
                          grader=Stub(graded([c1, c2])), generator=Stub(generated('Both.', ['c1', 'c2'])))
    result = sup.run('Loan period and overdue fee?', settings={'retrieval_mode': 'keyword', 'top_k': 3})
    assert order(result) == ['router', 'planner', 'retriever', 'retriever', 'reranker', 'grader',
                             'generator', 'verifier']
    assert [c['query'] for c in retriever.calls] == ['loan period days', 'overdue fee per day']
    assert all(c['retrieval_mode'] == 'keyword' and c['top_k'] == 3 for c in retriever.calls)
    rerank_in, grade_in = agents['reranker'].calls[0], agents['grader'].calls[0]
    for call in (rerank_in, grade_in):
        assert call['query'] == 'Loan period and overdue fee?'
        assert call['subquestions'] == ['Loan period?', 'Overdue fee?']
    assert {c['chunk_id'] for c in rerank_in['evidence']} == {'c1', 'c2'}
    assert result['subquestions'] == ['Loan period?', 'Overdue fee?']
    assert [a['subquestion'] for a in result['retrieval_attempts']] == ['Loan period?', 'Overdue fee?']
    assert result['sources'] and {s['chunk_id'] for s in result['sources']} == {'c1', 'c2'}


def test_follow_up_is_rewritten_before_search():
    followup = {'status': 'ok', 'mode': 'followup', 'standalone_question': 'What is the probation credit limit next term?',
                'needs_clarification': False, 'clarification_question': '', 'summary': 'resolved', 'error': None}
    history = [{'role': 'user', 'content': 'What is probation?'}, {'role': 'assistant', 'content': 'A status.'}]
    sup, agents, retriever = make(router=Stub(route(follow=True)), rewriter=Stub(followup))
    result = sup.run('And next term?', history=history)
    assert order(result)[:3] == ['router', 'rewriter', 'retriever']
    assert agents['rewriter'].calls[0]['mode'] == 'followup' and agents['rewriter'].calls[0]['history'] == history
    assert retriever.calls[0]['query'] == 'What is the probation credit limit next term?'
    assert agents['grader'].calls[0]['query'] == 'What is the probation credit limit next term?'
    assert result['question_used'] == 'What is the probation credit limit next term?'


def test_unresolvable_follow_up_asks_the_user():
    unresolved = {'status': 'ok', 'mode': 'followup', 'standalone_question': '', 'needs_clarification': True,
                  'clarification_question': 'Which regulation do you mean?', 'summary': '', 'error': None}
    sup, _, retriever = make(router=Stub(route(follow=True)), rewriter=Stub(unresolved))
    result = sup.run('Is that allowed?', history=[{'role': 'user', 'content': 'hi'}])
    assert result['status'] == 'clarification_needed' and result['message'] == 'Which regulation do you mean?'
    assert retriever.calls == []


# ---------------------------------------------------------------- retry behaviour
def test_insufficient_evidence_rewrites_searches_and_keeps_earlier_candidates():
    c1, c2 = chunk('c1'), chunk('c2')
    retriever = Fake({'Fee and deadline?': found(c1), 'registration deadline date': found(c2)})
    grader = Stub(graded([c1], ['Deadline?'], ['deadline date']), graded([c1, c2]))
    plan_sub = {'status': 'ok', 'complexity': 'complex', 'summary': '', 'subquestions': ['Fee?', 'Deadline?'],
                'retrieval_plan': [{'subquestion': 'Fee?', 'query': 'Fee and deadline?'},
                                   {'subquestion': 'Deadline?', 'query': 'Fee and deadline?'}], 'error': None}
    sup, agents, _ = make(router=Stub(route(complexity='complex')), planner=Stub(plan_sub),
                          rewriter=Stub(new_queries('registration deadline date')), retriever=retriever,
                          grader=grader, generator=Stub(generated('ok', ['c1', 'c2'])))
    result = sup.run('Fee and deadline?')
    assert result['status'] == 'answered'
    assert order(result) == ['router', 'planner', 'retriever', 'reranker', 'grader', 'rewriter', 'retriever',
                             'reranker', 'grader', 'generator', 'verifier']
    retry_in = agents['rewriter'].calls[0]
    assert retry_in['mode'] == 'retry' and retry_in['missing_subquestions'] == ['Deadline?']
    assert retry_in['missing_information'] == ['deadline date']
    assert retry_in['queries_tried'] == [{'query': 'Fee and deadline?', 'mode': 'hybrid'}]
    assert {c['chunk_id'] for c in agents['reranker'].calls[1]['evidence']} == {'c1', 'c2'}   # c1 retained
    assert result['counters']['retrieval_rounds'] == 2 and 'retry_search' in decisions(result)


def test_accepted_evidence_survives_a_later_rerank_cap():
    c1, c2, c3 = chunk('c1'), chunk('c2'), chunk('c3')
    reranker = Stub(lambda s: {'status': 'ok', 'evidence': [c for c in s['evidence'] if c['chunk_id'] != 'c1'][:1],
                               'context_chars': 0, 'error': None})
    grader = Stub(graded([c1], ['B?'], ['b']), graded([c1, c3]))
    retriever = Fake({'q?': found(c1, c2), 'other': found(c3)})
    sup, agents, _ = make(retriever=retriever, reranker=reranker, grader=grader,
                          rewriter=Stub(new_queries('other')), generator=Stub(generated('a', ['c1'])))
    sup.run('q?')
    regrade_input = {c['chunk_id'] for c in agents['grader'].calls[1]['evidence']}
    assert 'c1' in regrade_input          # accepted earlier, re-added although the reranker dropped it


def test_repeated_rewrite_falls_back_to_another_retrieval_mode_never_the_same_search():
    grader = Stub(graded([], ['q?'], ['x']), graded([chunk('c1')]))
    retriever = Fake(default=found(chunk('c1')))
    sup, agents, _ = make(rewriter=Stub(no_queries()), grader=grader, retriever=retriever)
    result = sup.run('q?')
    assert result['status'] == 'answered'
    assert [(c['query'], c['retrieval_mode']) for c in retriever.calls] == [('q?', 'hybrid'), ('q?', 'semantic')]


def test_search_exhaustion_stops_after_every_mode_was_tried():
    sup, agents, retriever = make(grader=Stub(graded([], ['q?'], ['no info'])), rewriter=Stub(no_queries()),
                                  config=OrchestratorConfig(max_retrieval_rounds=10))
    result = sup.run('q?')
    pairs = [(c['query'], c['retrieval_mode']) for c in retriever.calls]
    assert pairs == [('q?', 'hybrid'), ('q?', 'semantic'), ('q?', 'keyword')]
    assert len(set(pairs)) == len(pairs)
    assert result['status'] == 'insufficient_evidence' and result['code'] == 'search_exhausted'
    assert agents['generator'].calls == []


def test_retry_limit_stops_with_explicit_insufficient_evidence_message():
    counter = itertools.count()
    rewriter = Stub(lambda s: new_queries(f'variant {next(counter)}'))
    sup, agents, retriever = make(grader=Stub(graded([], ['q?'], ['the fee amount'])), rewriter=rewriter,
                                  config=OrchestratorConfig(max_retrieval_rounds=3))
    result = sup.run('q?')
    assert result['status'] == 'insufficient_evidence' and result['code'] == 'retrieval_limit'
    assert result['counters']['retrieval_rounds'] == 3 and len(retriever.calls) == 3
    assert agents['generator'].calls == [] and agents['verifier'].calls == []
    assert 'do not contain enough information' in result['message'] and 'the fee amount' in result['message']
    assert result['missing_information'] == ['the fee amount']
    assert result['answer'] is None and result['sources'] == []


def test_empty_retrieval_goes_through_grading_then_retry():
    sup, agents, _ = make(retriever=Fake(default=found()), grader=Stub(graded([], ['q?'], ['x'])),
                          rewriter=Stub(new_queries('another wording')),
                          config=OrchestratorConfig(max_retrieval_rounds=2))
    result = sup.run('q?')
    assert result['status'] == 'insufficient_evidence'
    assert [a['num_results'] for a in result['retrieval_attempts']] == [0, 0]


def test_empty_knowledge_base_is_reported_without_searching(tmp_path):
    kb = KnowledgeBase(tmp_path, embedder=create_embedder('hash'))
    sup, _, retriever = make(kb=kb)
    result = sup.run('What is the policy?')
    assert result['status'] == 'insufficient_evidence' and result['code'] == 'empty_knowledge_base'
    assert retriever.calls == [] and 'no indexed documents' in result['message']


# ---------------------------------------------------------------- verification feedback
def test_verifier_revision_goes_back_to_the_generator_with_feedback():
    sup, agents, _ = make(generator=Stub(generated('First.', ['c1']), generated('Second.', ['c1'])),
                          verifier=Stub(verdict('revise', 'Claim 2 is unsupported.'), verdict()))
    result = sup.run('q?')
    assert result['status'] == 'answered' and result['answer'] == 'Second.'
    second = agents['generator'].calls[1]
    assert second['feedback'] == 'Claim 2 is unsupported.' and second['previous_answer'] == 'First.'
    assert agents['generator'].calls[0]['feedback'] is None
    assert order(result)[-4:] == ['generator', 'verifier', 'generator', 'verifier']
    assert result['counters']['revisions'] == 1


def test_endless_revision_requests_are_bounded():
    sup, agents, _ = make(verifier=Stub(verdict('revise', 'still wrong')),
                          config=OrchestratorConfig(max_revisions=2))
    result = sup.run('q?')
    assert result['status'] == 'failed' and result['code'] == 'revision_limit'
    assert len(agents['generator'].calls) == 3 and len(agents['verifier'].calls) == 3
    assert result['answer'] is None and 'could not be completed' in result['message']


def test_answer_citing_non_accepted_chunks_is_revised_before_verification():
    sup, agents, _ = make(generator=Stub(generated('x', ['other']), generated('y', ['c1'])))
    result = sup.run('q?')
    assert result['status'] == 'answered' and result['citations'] == ['c1']
    assert len(agents['verifier'].calls) == 1
    assert 'not accepted evidence' in agents['generator'].calls[1]['feedback']
    uncited = make(generator=Stub(generated('x', [])), config=OrchestratorConfig(max_revisions=0))[0].run('q?')
    assert uncited['code'] == 'revision_limit'


def test_verifier_requesting_more_evidence_triggers_another_bounded_search():
    c1, c2 = chunk('c1'), chunk('c2')
    retriever = Fake({'q?': found(c1), 'more detail': found(c2)})
    sup, agents, _ = make(retriever=retriever, rewriter=Stub(new_queries('more detail')),
                          grader=Stub(graded([c1]), graded([c1, c2])),
                          generator=Stub(generated('thin', ['c1']), generated('full', ['c1', 'c2'])),
                          verifier=Stub(verdict('retrieve_more', 'Missing the exception.', ['exception rule']),
                                        verdict()))
    result = sup.run('q?')
    assert result['status'] == 'answered' and result['answer'] == 'full'
    assert agents['rewriter'].calls[0]['missing_information'] == ['exception rule']
    assert result['counters']['retrieval_rounds'] == 2
    assert order(result).count('grader') == 2          # combined evidence is graded again


def test_endless_requests_for_more_evidence_hit_the_retrieval_limit():
    counter = itertools.count()
    sup, agents, _ = make(rewriter=Stub(lambda s: new_queries(f'again {next(counter)}')),
                          verifier=Stub(verdict('retrieve_more', 'need more')),
                          config=OrchestratorConfig(max_retrieval_rounds=2))
    result = sup.run('q?')
    assert result['status'] == 'insufficient_evidence' and result['code'] == 'retrieval_limit'
    assert result['counters']['retrieval_rounds'] == 2


def test_general_answer_that_needs_documents_is_rerouted_once():
    sup, agents, retriever = make(router=Stub(route('general')),
                                  generator=Stub(generated('guess', [], grounded=False), generated('doc based', ['c1'])),
                                  verifier=Stub(verdict('retrieve_more', 'Needs the documents.'), verdict()))
    result = sup.run('What is the fee?')
    assert result['status'] == 'answered' and result['route'] == 'knowledge' and result['grounded']
    assert 'reroute_to_knowledge' in decisions(result) and len(retriever.calls) == 1


def test_global_step_cap_stops_any_runaway_loop():
    sup, agents, _ = make(verifier=Stub(verdict('revise', 'again')),
                          config=OrchestratorConfig(max_revisions=5, max_steps=8))
    result = sup.run('q?')
    assert result['status'] == 'failed' and result['code'] == 'step_limit' and result['counters']['steps'] == 8


# ---------------------------------------------------------------- failures
def test_technical_grader_error_is_retried_and_is_not_an_evidence_decision():
    sup, agents, _ = make(grader=Stub(ERR, graded([chunk('c1')])))
    result = sup.run('q?')
    assert result['status'] == 'answered' and result['counters']['technical_retries'] == 1
    grade_events = [e for e in result['events'] if e['agent'] == 'grader']
    assert [(e['status'], e['attempt']) for e in grade_events] == [('error', 1), ('ok', 2)]
    assert result['errors'] == [{'agent': 'grader', 'step': 'grade', 'attempt': 1, 'message': 'boom'}]
    assert 'retry_agent' in decisions(result)


def test_persistent_grader_error_fails_instead_of_reporting_insufficient_evidence():
    sup, agents, _ = make(grader=Stub(ERR))
    result = sup.run('q?')
    assert result['status'] == 'failed' and result['code'] == 'grader_failed' and result['failed_agent'] == 'grader'
    assert len(agents['grader'].calls) == 2 and agents['generator'].calls == []
    assert 'boom' in result['message']


@pytest.mark.parametrize('bad', [RuntimeError('crash'), None, ['x'], {'status': 'ok'},
                                 {'status': 'ok', 'sufficient': 'yes', 'accepted_evidence': [],
                                  'missing_subquestions': [], 'missing_information': []},
                                 {'status': 'ok', 'sufficient': True, 'accepted_evidence': ['not a chunk'],
                                  'missing_subquestions': [], 'missing_information': []}])
def test_crashes_and_malformed_results_are_contained(bad):
    sup, agents, _ = make(grader=Stub(bad), config=OrchestratorConfig(max_agent_retries=0))
    result = sup.run('q?')
    assert result['status'] == 'failed' and result['code'] == 'grader_failed'
    assert len(result['errors']) == 1


def test_retries_can_be_disabled():
    sup, agents, _ = make(generator=Stub(ERR), config=OrchestratorConfig(max_agent_retries=0))
    assert sup.run('q?')['code'] == 'generator_failed' and len(agents['generator'].calls) == 1


def test_router_failure_defaults_to_document_search():
    sup, agents, retriever = make(router=Stub(ERR))
    result = sup.run('q?')
    assert result['status'] == 'answered' and result['route'] == 'knowledge'
    assert len(agents['router'].calls) == 2 and 'router_fallback' in decisions(result) and retriever.calls


def test_planner_failure_falls_back_to_a_single_search():
    sup, agents, retriever = make(router=Stub(route(complexity='complex')), planner=Stub(ERR))
    result = sup.run('Loan period and overdue fee?')
    assert result['status'] == 'answered' and result['subquestions'] == []
    assert 'planner_fallback' in decisions(result) and len(retriever.calls) == 1


def test_followup_rewriter_failure_uses_the_original_question():
    sup, agents, retriever = make(router=Stub(route(follow=True)), rewriter=Stub(ERR))
    result = sup.run('And next term?', history=[{'role': 'user', 'content': 'x'}])
    assert result['status'] == 'answered' and retriever.calls[0]['query'] == 'And next term?'
    assert 'followup_fallback' in decisions(result)


def test_retry_rewriter_failure_still_tries_another_retrieval_mode():
    sup, agents, retriever = make(rewriter=Stub(ERR), grader=Stub(graded([], ['q?'], ['x']), graded([chunk('c1')])))
    result = sup.run('q?')
    assert result['status'] == 'answered'
    assert [c['retrieval_mode'] for c in retriever.calls] == ['hybrid', 'semantic']
    assert 'rewriter_fallback' in decisions(result)


def test_retriever_errors_fail_the_run_and_are_logged_as_attempts():
    retriever = Fake(default={'status': 'error', 'evidence': [], 'error': 'Knowledge base needs rebuilding before retrieval.'})
    sup, agents, _ = make(retriever=retriever)
    result = sup.run('q?')
    assert result['status'] == 'failed' and result['code'] == 'retriever_failed'
    assert 'needs rebuilding' in result['message'] and len(retriever.calls) == 2
    assert [a['status'] for a in result['retrieval_attempts']] == ['error', 'error']
    assert agents['grader'].calls == []


def test_agent_that_mutates_its_input_cannot_corrupt_the_state():
    def evil(state):
        state['evidence'][0]['text'] = 'TAMPERED'
        state['subquestions'].append('injected')
        return pass_through(state)

    original = chunk('c1', 'Original text.')
    sup, agents, _ = make(retriever=Fake(default=found(original)), reranker=Stub(evil),
                          grader=Stub(lambda s: graded([original])))
    result = sup.run('q?')
    assert result['sources'][0]['text'] == 'Original text.' and result['subquestions'] == []


# ---------------------------------------------------------------- events, decisions, settings
def test_events_decisions_counters_and_listener():
    seen = []
    sup, agents, _ = make()
    result = sup.run('q?', session_id='s-1', on_event=seen.append)
    assert [e['seq'] for e in result['events']] == list(range(1, 7))
    required = {'seq', 'agent', 'step', 'attempt', 'tool', 'status', 'started_at', 'duration_ms', 'summary', 'error'}
    assert all(required <= e.keys() for e in result['events'])
    assert all(e['duration_ms'] > 0 for e in result['events'])
    assert seen == result['events']
    assert result['events'][1]['tool'] == 'retrieve' and 'route=knowledge' in result['events'][0]['summary']
    assert result['session_id'] == 's-1' and result['duration_ms'] > 0
    assert result['counters']['calls_by_agent'] == {'router': 1, 'retriever': 1, 'reranker': 1,
                                                    'grader': 1, 'generator': 1, 'verifier': 1}
    assert result['counters']['agent_calls'] == 6 and result['counters']['technical_retries'] == 0
    assert decisions(result) == ['route_knowledge', 'planner_skipped', 'evidence_sufficient',
                                 'verdict_pass', 'verified']


def test_a_failing_event_listener_does_not_break_the_run():
    def listener(event):
        raise RuntimeError('ui crashed')

    result = make()[0].run('q?', on_event=listener)
    assert result['status'] == 'answered' and result['errors'][0]['agent'] == 'listener'


def test_result_is_json_serializable_even_with_numpy_scores():
    c = chunk('c1', score=np.float32(0.75))
    sup, _, _ = make(retriever=Fake(default=found(c)), grader=Stub(graded([c])))
    result = sup.run('q?')
    assert json.loads(json.dumps(result))['sources'][0]['score'] == 0.75


def test_settings_overrides_are_validated_and_applied_per_run():
    sup, _, retriever = make()
    sup.run('q?', settings={'top_k': 2, 'retrieval_mode': 'semantic'})
    sup.run('q?')
    assert [(c['top_k'], c['retrieval_mode']) for c in retriever.calls] == [(2, 'semantic'), (5, 'hybrid')]
    for settings in ({'top_k': 0}, {'retrieval_mode': 'fuzzy'}, {'nonsense': 1}, {'top_k': True}, 'bad'):
        result = sup.run('q?', settings=settings)
        assert result['status'] == 'failed' and result['code'] == 'invalid_request' and result['events'] == []
    assert sup.run('q?', history='not a list')['code'] == 'invalid_request'


def test_sessions_are_isolated_and_the_supervisor_keeps_no_run_state():
    sup, agents, _ = make()
    history_a = [{'role': 'user', 'content': 'secret topic A'}, {'role': 'assistant', 'content': 'ok'}]
    first = sup.run('q?', session_id='A', history=history_a)
    second = sup.run('q?', session_id='B')
    assert agents['router'].calls[0]['history'] == history_a and agents['router'].calls[1]['history'] == []
    assert 'secret topic A' not in json.dumps(second)
    assert first['session_id'] == 'A' and second['session_id'] == 'B'


def test_constructor_requires_all_agents_and_the_retrieve_tool():
    agents = make()[1]
    registry = build_retrieval_registry(Fake())
    with pytest.raises(ValueError):
        Supervisor({k: v for k, v in agents.items() if k != 'verifier'}, registry)
    from kbai.orchestration.tool_registry import ToolRegistry
    with pytest.raises(ValueError):
        Supervisor(agents, ToolRegistry())


@pytest.mark.parametrize('field,value', [('top_k', 0), ('max_steps', 1), ('retrieval_mode', 'x'),
                                         ('max_revisions', -1), ('context_budget', True)])
def test_config_validation(field, value):
    with pytest.raises(ValueError):
        OrchestratorConfig(**{field: value})


# ---------------------------------------------------------------- decide(): the transition function
def state(**kw):
    s = SharedState(question='q?', route='knowledge', plan_done=True, grade={'sufficient': True})
    for key, value in kw.items():
        setattr(s, key, value)
    return s


@pytest.mark.parametrize('kw,expected', [
    (dict(route=None), 'route'),
    (dict(route='clarify'), 'stop'),
    (dict(is_follow_up=True), 'followup'),
    (dict(plan_done=False), 'plan'),
    (dict(pending=[{}]), 'retrieve'),
    (dict(needs_rerank=True), 'rerank'),
    (dict(needs_grade=True), 'grade'),
    (dict(need_more={'x': 1}), 'retry_rewrite'),
    (dict(need_more={'x': 1}, search_exhausted=True), 'stop'),
    (dict(need_more={'x': 1}, rounds=3), 'stop'),
    (dict(grade=None), 'stop'),
    (dict(), 'generate'),
    (dict(route='general', grade=None), 'generate'),
    (dict(answer={'text': 'a'}), 'verify'),
    (dict(answer={'text': 'a'}, verification={'verdict': 'pass'}), 'stop'),
    (dict(answer={'text': 'a'}, verification={'verdict': 'revise'}, revisions=1), 'generate'),
    (dict(answer={'text': 'a'}, verification={'verdict': 'revise'}, revisions=3), 'stop'),
])
def test_decide_transitions(kw, expected):
    step = make()[0].decide(state(**kw))
    assert step.name == expected
    if expected == 'stop':
        assert step.outcome and step.code


def test_decide_stop_outcomes():
    sup = make()[0]
    assert sup.decide(state(route='clarify')).outcome == 'clarification_needed'
    assert sup.decide(state(need_more={'x': 1}, rounds=3)).code == 'retrieval_limit'
    assert sup.decide(state(answer={}, verification={'verdict': 'pass'})).outcome == 'answered'
    assert sup.decide(state(answer={}, verification={'verdict': 'revise'}, revisions=9)).outcome == 'failed'
    assert sup.decide(state(kb_overview={'documents': 0, 'names': []})).code == 'empty_knowledge_base'


def test_decide_is_pure():
    s = state(need_more={'x': 1})
    before = copy.deepcopy(s)
    make()[0].decide(s)
    assert s == before


# ---------------------------------------------------------------- integration with the real Task 2 agents
def test_end_to_end_with_real_retriever_reranker_and_grader(tmp_path):
    kb = KnowledgeBase(tmp_path, embedder=create_embedder('hash'))
    for name, text in [('registration.txt', 'Academic probation limits registration to 12 credits.'),
                       ('graduation.txt', 'Probation ends when the CGPA reaches 2.0.'),
                       ('library.txt', 'The library lends books for 14 days.')]:
        assert kb.add_document(name, text.encode()).status == 'indexed'
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        data = json.loads(prompt.split('\nData:\n', 1)[1])
        if 'route the latest user message' in prompt:
            return json.dumps({'route': 'knowledge', 'summary': 'Uses the documents.', 'is_follow_up': False,
                               'complexity': 'complex', 'clarification_question': ''})
        if 'planning component' in prompt:
            subs = ['How many credits are allowed on probation?', 'When does probation end?']
            return json.dumps({'complexity': 'complex', 'subquestions': subs, 'summary': 'two facts',
                               'retrieval_plan': [{'subquestion': s, 'query': s} for s in subs]})
        if 'Assess whether the supplied document passages' in prompt:
            words = {0: '12 credits', 1: 'CGPA'}
            out = []
            for item in data['subquestions']:
                ids = [c['chunk_id'] for c in data['evidence'] if words[item['id']] in c['text']]
                out.append({'id': item['id'], 'covered': bool(ids), 'chunk_ids': ids,
                            'missing_information': '' if ids else 'missing'})
            return json.dumps({'assessments': out})
        raise AssertionError('unexpected prompt')

    def scorer(pairs):
        return [5.0 if ('credits' in q and '12 credits' in t) or ('end' in q and 'CGPA' in t) else -5.0
                for q, t in pairs]

    generator = Stub(lambda s: generated('12 credits; ends at CGPA 2.0.', [c['chunk_id'] for c in s['accepted_evidence']]))
    supervisor = build_supervisor(kb, llm, generator, Stub(verdict()), reranker=Reranker(scorer=scorer),
                                  config=OrchestratorConfig(top_k=2))
    result = supervisor.run('What credits and when does probation end?')
    assert result['status'] == 'answered', result['message']
    assert order(result) == ['router', 'planner', 'retriever', 'retriever', 'reranker', 'grader', 'generator', 'verifier']
    assert {s['doc_name'] for s in result['sources']} == {'registration.txt', 'graduation.txt'}
    assert all(kb.chunk_exists(s['chunk_id']) for s in result['sources'])
    json.dumps(result)                                      # real numpy scores must serialize
    assert len(prompts) == 3                                # router, planner, one grading call
