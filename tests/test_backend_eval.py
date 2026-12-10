"""Tests for AppBackend (GUI contract) and the evaluation module. Offline: hash embedder + scripted LLM."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kbai.service.backend import AppBackend
from kbai.evaluation import (SYSTEMS, claim_supported, evaluate, fact_present, failed_cases, index_corpus,
                        is_abstention, is_clarification, key_fact_recall, load_questions, score, summarize,
                        to_markdown)
from kbai.llm.llm_backend import AnthropicChatLLM, HFChatLLM, LLMClient, create_llm, strip_reasoning
from kbai.retrieval.reranker import Reranker

DATA = Path(__file__).resolve().parent.parent / 'eval_data'


def scripted(prompt):
    """LLM double that answers each agent's prompt from its data payload (no canned answers)."""
    data = json.loads(prompt.split('\nData:\n', 1)[1]) if '\nData:\n' in prompt else {}
    if 'route the latest user message' in prompt:
        msg = data['message'].lower()
        if len(msg.split()) < 3:
            return json.dumps({'route': 'clarify', 'summary': 'vague', 'clarification_question': 'Which topic?'})
        return json.dumps({'route': 'knowledge', 'summary': 'doc question', 'is_follow_up': False, 'complexity': 'simple'})
    if 'Assess whether the supplied document passages' in prompt:
        out = []
        for item in data['subquestions']:
            words = {w for w in item['question'].lower().replace('?', '').split() if len(w) > 3}
            ids = [c['chunk_id'] for c in data['evidence'] if words & set(c['text'].lower().replace('.', '').split())]
            out.append({'id': item['id'], 'covered': bool(ids), 'chunk_ids': ids[:1],
                        'missing_information': '' if ids else 'not found'})
        for o in out:
            o['covered'] = bool(o['chunk_ids'])
            o['missing_information'] = '' if o['covered'] else 'not found'
        return json.dumps({'assessments': out})
    if 'Answer the question using ONLY the numbered passages' in prompt:
        return f"{data['passages'][0]['text']} [{data['passages'][0]['id']}]"
    if 'Check an answer against the passages' in prompt:
        return json.dumps({'verdict': 'pass', 'reason': 'Supported.', 'missing_information': []})
    if 'Answer the question briefly' in prompt:
        return 'I do not know.'
    raise AssertionError('unexpected prompt: ' + prompt[:80])


def overlap_scorer(pairs):
    return [float(len(set(q.lower().split()) & set(t.lower().split()))) for q, t in pairs]


@pytest.fixture
def backend(tmp_path):
    return AppBackend(tmp_path / 'app', llm=scripted, embedder='hash', reranker=Reranker(scorer=overlap_scorer))


def upload(backend):
    return backend.add_files([('registration.txt', b'Academic probation limits registration to twelve credit hours. '
                                                   b'Students must meet the adviser.'),
                              ('library.txt', b'The library lends books to undergraduate students for fourteen days.')])


# ---------------------------------------------------------------- AppBackend: Knowledge Base screen
def test_add_files_reports_each_outcome_without_raising(backend):
    outcomes = backend.add_files([('a.txt', b'Some meaningful policy text about libraries and loans.'),
                                  ('empty.txt', b''), ('bad.xyz', b'text'), ('a.txt', b'Some meaningful policy text about libraries and loans.')])
    assert [o['ok'] for o in outcomes] == [True, False, False, False]
    assert 'empty' in outcomes[1]['message'].lower() and outcomes[2]['message'] and 'already' in outcomes[3]['message']
    rows = backend.documents()
    assert [(r['name'], r['status']) for r in rows if r['name'] == 'a.txt'] == [('a.txt', 'indexed')]
    assert backend.kb_stats()['indexed_documents'] == 1


def test_remove_and_rebuild(backend):
    upload(backend)
    doc = backend.documents()[0]
    assert backend.remove_document(doc['doc_id']) >= 1
    assert len(backend.documents()) == 1 and backend.document_chunks(doc['doc_id']) == []
    assert backend.rebuild_index()['chunks'] >= 1
    with pytest.raises(Exception):
        backend.remove_document('doc_unknown')


# ---------------------------------------------------------------- Retrieval settings
def test_settings_validate_apply_and_persist(backend, tmp_path):
    assert backend.get_settings()['retrieval_mode'] == 'hybrid'
    assert backend.update_settings(top_k=3, retrieval_mode='keyword') == {'saved': ['retrieval_mode', 'top_k'], 'rebuilt': False}
    reopened = AppBackend(tmp_path / 'app', llm=scripted, embedder='hash')
    assert (reopened.get_settings()['top_k'], reopened.get_settings()['retrieval_mode']) == (3, 'keyword')


@pytest.mark.parametrize('changes', [{'top_k': 0}, {'top_k': '5'}, {'top_k': True}, {'top_k': 2.5}, {'retrieval_mode': 'fuzzy'},
                                     {'chunk_size': 50}, {'chunk_size': 300, 'chunk_overlap': 300}, {'chunk_overlap': -1},
                                     {'rerank_top_n': 0}, {'nonsense': 1}])
def test_invalid_settings_are_rejected_and_nothing_changes(backend, changes):
    before = backend.get_settings()
    with pytest.raises(ValueError):
        backend.update_settings(**changes)
    assert backend.get_settings() == before


def test_changing_chunking_rebuilds_the_index(backend):
    upload(backend)
    before = backend.kb_stats()['chunks']
    outcome = backend.update_settings(chunk_size=100, chunk_overlap=20)
    assert outcome['rebuilt'] is True and backend.get_settings()['chunk_size'] == 100
    assert backend.kb_stats()['chunks'] >= before and not backend.kb_stats()['needs_rebuild']
    assert backend.update_settings(chunk_size=100, chunk_overlap=20)['rebuilt'] is False


# ---------------------------------------------------------------- Chat, Sources, Agent Activity
def test_chat_records_turns_sources_and_events(backend):
    upload(backend)
    session = backend.new_session()
    result = backend.chat(session, 'How many credit hours does probation allow?')
    assert result['status'] == 'answered' and result['sources'] and result['usage']['llm_calls'] >= 3
    messages = backend.messages(session)
    assert [m['role'] for m in messages] == ['user', 'assistant']
    meta = messages[1]['meta']
    assert meta['sources'][0]['text'] and meta['events'][0]['agent'] == 'router' and meta['status'] == 'answered'
    assert backend.sessions()[0]['messages'] == 2


def test_clarification_and_empty_questions(backend):
    upload(backend)
    session = backend.new_session()
    assert backend.chat(session, 'Help me')['status'] == 'clarification_needed'
    assert backend.chat(session, '   ')['code'] == 'empty_question'
    assert [m['role'] for m in backend.messages(session)] == ['user', 'assistant']       # the empty one is not recorded
    backend.clear_history(session)
    assert backend.messages(session) == []
    with pytest.raises(KeyError):
        backend.chat('s-missing', 'hello there')


def test_sessions_do_not_leak_history_into_each_other(backend):
    upload(backend)
    a, b = backend.new_session(), backend.new_session()
    backend.chat(a, 'How many credit hours does probation allow?')
    seen = []
    backend.supervisor.agents['router'].llm = lambda p: seen.append(p) or scripted(p)
    backend.chat(b, 'How long are library books lent?')
    assert 'probation' not in seen[0].split('\nData:\n')[1].split('"history"')[1].split('"knowledge_base"')[0]


def test_stale_index_is_rebuilt_before_chat(backend):
    upload(backend)
    backend.kb.needs_rebuild = True
    result = backend.chat(backend.new_session(), 'How many credit hours does probation allow?')
    assert result['rebuilt_index'] is True and result['status'] == 'answered'


def test_empty_knowledge_base_gives_a_clear_message(backend):
    result = backend.chat(backend.new_session(), 'How many credit hours does probation allow?')
    assert result['status'] == 'insufficient_evidence' and 'no indexed documents' in result['message']


# ---------------------------------------------------------------- llm_backend
def test_llm_client_counts_calls_and_usage():
    def fn(prompt):
        return 'ok'
    fn.last_usage = (10, 3)
    client = LLMClient(fn)
    client('a'), client('b')
    assert client.usage()['llm_calls'] == 2 and client.usage()['prompt_tokens'] == 20 and client.usage()['completion_tokens'] == 6
    client.reset_usage()
    assert client.usage()['llm_calls'] == 0
    with pytest.raises(TypeError):
        LLMClient('x')
    assert strip_reasoning('<think>secret</think>Answer.') == 'Answer.'
    assert strip_reasoning('hidden</think> visible') == 'visible'


def _fake_anthropic(text_blocks, usage=(11, 7)):
    """Stand-in for anthropic.Anthropic(): records the arguments of messages.create."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        blocks = [SimpleNamespace(type='text', text=t) for t in text_blocks]
        blocks.insert(0, SimpleNamespace(type='thinking', thinking='not text'))
        return SimpleNamespace(content=blocks, usage=SimpleNamespace(input_tokens=usage[0], output_tokens=usage[1]))
    return SimpleNamespace(messages=SimpleNamespace(create=create)), calls


def test_anthropic_backend_joins_text_strips_reasoning_and_counts_usage():
    client, calls = _fake_anthropic(['<think>hidden</think>Part one. ', 'Part two.'])
    llm = AnthropicChatLLM('claude-x', max_tokens=123, client=client)
    wrapped = LLMClient(llm, name='anthropic:claude-x')
    assert wrapped('What is 2+2?') == 'Part one. Part two.'
    assert calls == [{'model': 'claude-x', 'max_tokens': 123, 'messages': [{'role': 'user', 'content': 'What is 2+2?'}]}]
    assert 'temperature' not in calls[0]      # the API rejects `temperature` for the Claude 5 models
    wrapped('again')
    assert wrapped.usage()['llm_calls'] == 2 and wrapped.usage()['prompt_tokens'] == 22
    assert wrapped.usage()['completion_tokens'] == 14
    assert AnthropicChatLLM('m').max_tokens == 1024


def test_create_llm_selects_backend_and_rejects_unknown_specs(monkeypatch):
    llm = create_llm('anthropic:claude-x')
    assert isinstance(llm, LLMClient) and isinstance(llm.fn, AnthropicChatLLM) and llm.name == 'anthropic:claude-x'
    assert llm.fn.model_name == 'claude-x'              # no network access and no key needed to build it
    hf = create_llm('hf:some/model')
    assert isinstance(hf.fn, HFChatLLM) and hf.fn.model_name == 'some/model'
    monkeypatch.setenv('KB_LLM', 'anthropic:claude-y')
    assert create_llm().fn.model_name == 'claude-y'
    for bad in ('anthropic:', 'openai:gpt', 'nonsense', 'hf:'):
        with pytest.raises(ValueError, match="'hf:<model id>' or 'anthropic:<model id>'"):
            create_llm(bad)


# ---------------------------------------------------------------- evaluation: text checks and scoring
def test_fact_matching_is_case_comma_and_alternative_insensitive():
    assert fact_present('Tuition is 3500 EGP.', ['3,500']) and fact_present('about TWELVE credits', ['12', 'twelve'])
    assert not fact_present('about eleven', ['12', 'twelve'])
    assert key_fact_recall('12 credits and probation', [['12'], ['probation'], ['CGPA']]) == pytest.approx(2 / 3)
    assert key_fact_recall('anything', []) is None


def test_abstention_clarification_and_claim_support_detectors():
    assert is_abstention('The documents do not contain this information.') and not is_abstention('It is 14 days.')
    assert is_abstention('The opening hours are not provided in the given passages.') and is_abstention('Fees are not listed in the documents.')
    assert not is_abstention('Extra time is not given to late students, who may enter within 30 minutes.')
    assert is_clarification('Which deadline do you mean?') and is_clarification('Could you clarify the course?')
    assert not is_clarification('The deadline is 1 August, as stated in the handbook, for all students who apply.')
    assert claim_supported('The deposit is 2,000 EGP.', ['A refundable deposit of 2,000 EGP is required.'])
    assert not claim_supported('The deposit is 5,000 EGP.', ['A refundable deposit of 2,000 EGP is required.'])
    assert not claim_supported('Parking costs money on campus weekdays.', ['The library lends books.'])


class FakeKB:
    def chunk_exists(self, cid):
        return cid in {'c1', 'c2'}

    def get_chunk(self, cid):
        return {'c1': {'doc_name': 'a.txt'}, 'c2': {'doc_name': 'b.txt'}}.get(cid)


def run_stub(**over):
    base = {'answer': '', 'status': 'answered', 'citations': [], 'sources': [], 'claims': [], 'evidence_ids': [],
            'agent_calls': 1, 'retrieval_rounds': 0, 'error': None}
    return {**base, **over}


def q(behavior, **over):
    base = {'id': 'q', 'category': 'answerable', 'question': 'x?', 'history': [], 'reference_answer': 'r',
            'key_facts': [['14']], 'expected_sources': ['a.txt'], 'expected_behavior': behavior}
    return {**base, **over}


def test_scoring_by_expected_behavior():
    kb = FakeKB()
    right = score(q('answer'), run_stub(answer='14 days'), kb, 'direct_llm')
    assert right['correct'] and right['correctness'] == 1.0 and right['citation_validity'] is None
    assert not score(q('answer'), run_stub(answer='no idea'), kb, 'direct_llm')['correct']
    assert score(q('answer', key_facts=[['14'], ['days']]), run_stub(answer='14'), kb, 'direct_llm')['correctness'] == 0.5
    assert score(q('abstain', key_facts=[], expected_sources=[]),
                 run_stub(answer='', status='insufficient_evidence'), kb, 'agentic_rag')['correct']
    assert not score(q('abstain', key_facts=[], expected_sources=[]), run_stub(answer='It costs 5.'), kb, 'direct_llm')['correct']
    assert score(q('clarify', key_facts=[], expected_sources=[]),
                 run_stub(answer='Which?', status='clarification_needed'), kb, 'agentic_rag')['correct']
    assert score(q('abstain', key_facts=[], expected_sources=[]), run_stub(status='failed'), kb, 'agentic_rag')['correctness'] == 0.0


def test_scoring_faithfulness_metrics_for_rag_systems():
    kb = FakeKB()
    src = {'chunk_id': 'c1', 'doc_name': 'a.txt', 'text': 'Books are lent for 14 days.'}
    run = run_stub(answer='Books are lent for 14 days [1].', citations=['c1', 'ghost'], sources=[src],
                   claims=[{'text': 'Books are lent for 14 days.', 'chunk_ids': ['c1']}], evidence_ids=['c1', 'c2'])
    m = score(q('answer'), run, kb, 'agentic_rag')
    assert m['citation_validity'] == 0.5 and m['claim_support'] == 1.0
    assert m['source_precision'] == 1.0 and m['retrieval_recall'] == 1.0
    assert score(q('answer'), run_stub(answer='14 days'), kb, 'traditional_rag')['citation_validity'] is None


# ---------------------------------------------------------------- evaluation: full run on real dataset files
def test_dataset_files_are_valid_and_indexable(backend):
    questions = load_questions(DATA / 'questions.json')
    assert len(questions) >= 20 and {q['category'] for q in questions} == {
        'answerable', 'multi_document', 'follow_up', 'ambiguous', 'unanswerable'}
    indexed, skipped, failed = index_corpus(backend.kb, DATA / 'corpus')
    assert (indexed, skipped, failed) == (20, 0, [])
    assert index_corpus(backend.kb, DATA / 'corpus') == (0, 20, [])
    names = {d['name'] for d in backend.documents()}
    assert all(s in names for question in questions for s in question['expected_sources'])


def test_load_questions_rejects_bad_schema(tmp_path):
    bad = tmp_path / 'q.json'
    bad.write_text(json.dumps({'questions': [{'id': 'q1', 'category': 'answerable'}]}))
    with pytest.raises(ValueError):
        load_questions(bad)
    bad.write_text(json.dumps([{**q('answer'), 'category': 'weird'}]))
    with pytest.raises(ValueError):
        load_questions(bad)


def test_three_systems_run_on_the_same_questions_and_summarize(backend):
    upload(backend)
    questions = [q('answer', id='q1', question='How many credit hours does probation allow?', key_facts=[['twelve']],
                   expected_sources=['registration.txt']),
                 q('clarify', id='q2', category='ambiguous', question='Help me', key_facts=[], expected_sources=[])]
    ctx = {**backend.evaluation_context(), 'settings': backend.settings_snapshot()}
    seen = []
    results = evaluate(questions, ctx, progress=lambda *a: seen.append(a))
    assert len(results['records']) == 6 and len(seen) == 6 and seen[-1][:2] == (6, 6)
    by = {(r['id'], r['system']): r for r in results['records']}
    assert by[('q1', 'agentic_rag')]['metrics']['correct'] and by[('q1', 'agentic_rag')]['run']['sources']
    assert by[('q1', 'traditional_rag')]['metrics']['correct']
    assert not by[('q1', 'direct_llm')]['metrics']['correct'] and by[('q1', 'direct_llm')]['metrics']['citation_validity'] is None
    assert by[('q2', 'agentic_rag')]['metrics']['correct'] and not by[('q2', 'direct_llm')]['metrics']['correct']
    assert by[('q1', 'direct_llm')]['efficiency']['llm_calls'] == 1 and by[('q1', 'agentic_rag')]['efficiency']['llm_calls'] >= 3
    assert by[('q1', 'agentic_rag')]['efficiency']['agent_calls'] >= 5
    summary = results['summary']
    assert set(summary) == set(SYSTEMS) and summary['direct_llm']['citation_validity'] is None
    assert summary['agentic_rag']['correctness'] == 1.0 and summary['direct_llm']['correctness'] == 0.0
    assert sorted((r['id'], r['system']) for r in failed_cases(results)) == [
        ('q1', 'direct_llm'), ('q2', 'direct_llm'), ('q2', 'traditional_rag')]   # only agentic RAG can ask for clarification
    assert len(failed_cases(results, limit=1)) == 1
    markdown = to_markdown(results)
    assert 'agentic_rag' in markdown and 'N/A' in markdown and 'Failed cases' in markdown
    json.dumps(results)


def test_one_broken_case_does_not_abort_the_evaluation(backend, monkeypatch):
    from kbai import evaluation
    upload(backend)
    monkeypatch.setitem(evaluation.RUNNERS, 'direct_llm', lambda q, ctx: 1 / 0)
    ctx = {**backend.evaluation_context(), 'settings': {}}
    results = evaluate([q('answer', question='How many credit hours does probation allow?')], ctx,
                       systems=('direct_llm', 'traditional_rag'))
    assert results['records'][0]['run']['status'] == 'failed' and 'ZeroDivisionError' in results['records'][0]['run']['error']
    assert results['records'][1]['run']['status'] in ('answered', 'insufficient_evidence')
    assert summarize(results['records'])['direct_llm']['failures'] == 1
