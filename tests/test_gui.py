"""GUI tests: pure helpers + headless Streamlit (AppTest) walks through all six screens on the real backend
code with an offline embedder and a scripted LLM double (the screens themselves are unmodified)."""
import json

import pytest
from streamlit.testing.v1 import AppTest

from kbai.service import backend as backend_module
from kbai.gui import gui_helpers as gh
from kbai.retrieval.reranker import Reranker
from kbai.llm.llm_backend import LLMClient
from test_backend_eval import overlap_scorer, scripted

APP = str(__import__('pathlib').Path(__file__).resolve().parent.parent / 'app.py')


# ---------------------------------------------------------------- helpers
def test_source_rows_follow_citation_numbers_and_flag_missing():
    sources = [{'chunk_id': 'c2', 'doc_name': 'b.txt', 'page': 2, 'score': 0.5, 'text': 'B'},
               {'chunk_id': 'c1', 'doc_name': 'a.txt', 'page': 1, 'score': 0.9, 'text': 'A'}]
    rows = gh.source_rows(sources, ['c1', 'c2', 'gone'])
    assert [(r['ref'], r['document']) for r in rows] == [(1, 'a.txt'), (2, 'b.txt'), (3, '(not found)')]
    assert gh.claim_rows([{'text': 'X', 'chunk_ids': ['c2', 'zzz']}, {'text': 'Y', 'chunk_ids': []}], ['c1', 'c2']) == [
        {'claim': 'X', 'sources': '[2]'}, {'claim': 'Y', 'sources': '(none)'}]
    assert gh.cited_numbers('A [2] and [1], again [2].') == [1, 2]


def test_event_and_status_formatting():
    event = {'seq': 1, 'agent': 'query_rewriter', 'step': 'rewrite', 'attempt': 1, 'status': 'error',
             'duration_ms': 12.345, 'summary': 'boom'}
    assert gh.event_rows([event])[0]['Duration (ms)'] == 12.3
    assert 'ERROR' in gh.live_line(event) and 'boom' in gh.live_line(event)
    assert gh.status_label('insufficient_evidence') == 'Not enough evidence' and gh.status_label(None) == 'Unknown'
    assert gh.event_rows(None) == []


def test_metric_tables_show_na_for_missing_values():
    summary = {'direct_llm': {'correctness': 0.25, 'citation_validity': None, 'failures': 0, 'by_category': {'answerable': 0.5}},
               'agentic_rag': {'correctness': 0.75, 'citation_validity': 1.0, 'failures': 1, 'by_category': {'answerable': 1.0, 'ambiguous': 0.0}}}
    rows = {r['Metric']: r for r in gh.metric_table(summary)}
    assert rows['Citation validity']['direct_llm'] == 'N/A' and rows['Citation validity']['agentic_rag'] == 1.0
    assert rows['Correctness']['agentic_rag'] == 0.75 and rows['Failed runs']['agentic_rag'] == 1
    cats = {r['Category']: r for r in gh.category_table(summary)}
    assert cats['ambiguous']['direct_llm'] == 'N/A' and cats['answerable']['agentic_rag'] == 1.0


def test_load_results_never_raises(tmp_path):
    assert gh.load_results(tmp_path / 'missing.json') is None
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    assert gh.load_results(bad) is None
    bad.write_text(json.dumps({'meta': {}}))
    assert gh.load_results(bad) is None
    good = {'meta': {}, 'records': [], 'summary': {}}
    bad.write_text(json.dumps(good))
    assert gh.load_results(bad) == good


def test_compare_and_disagreement():
    rec = lambda i, s, ok: {'id': i, 'system': s, 'metrics': {'correct': ok}}
    results = {'records': [rec('q1', 'a', True), rec('q1', 'b', False), rec('q2', 'a', True), rec('q2', 'b', True)]}
    assert gh.disagreement_ids(results) == ['q1'] and set(gh.compare_cases(results, 'q1')) == {'a', 'b'}


# ---------------------------------------------------------------- headless app
DOCS = [('registration.txt', b'Academic probation limits registration to twelve credit hours. Students must meet the adviser.'),
        ('library.txt', b'The library lends books to undergraduate students for fourteen days.')]


def reopen(tmp_path):
    """A fresh backend on the same data directory: shows what really reached the disk."""
    return backend_module.AppBackend(tmp_path / 'data', llm=scripted, embedder='hash')


@pytest.fixture
def make_app(tmp_path, monkeypatch):
    monkeypatch.setenv('KB_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('KB_EMBEDDER', 'hash')
    monkeypatch.setattr(backend_module, 'create_llm', lambda: LLMClient(scripted, name='scripted-test-llm'))
    monkeypatch.setattr(backend_module, 'Reranker', lambda: Reranker(scorer=overlap_scorer))

    def build(seeded=False):
        if seeded:
            reopen(tmp_path).add_files(DOCS)
        import streamlit as st
        st.cache_resource.clear()
        at = AppTest.from_file(APP, default_timeout=60)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        return at
    return build


@pytest.fixture
def app(make_app):
    return make_app()


def go(at, screen):
    at.sidebar.radio[0].set_value(screen).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_every_screen_renders_with_an_empty_knowledge_base(app):
    seen = {}
    for screen in ['Knowledge Base', 'Chat', 'Sources', 'Agent Activity', 'Retrieval Settings', 'Evaluation']:
        go(app, screen)
        seen[screen] = [h.value for h in app.header]
    assert seen['Knowledge Base'] == ['Knowledge Base'] and seen['Chat'] == ['Chat']
    assert seen['Evaluation'][0].startswith('Evaluation')
    go(app, 'Knowledge Base')
    assert 'The knowledge base is empty' in ' '.join(i.value for i in app.info)


def test_chat_flow_then_sources_and_activity(make_app):
    app = make_app(seeded=True)
    go(app, 'Chat')
    app.chat_input[0].set_value('How many credit hours does probation allow?').run()
    assert not app.exception, [e.value for e in app.exception]
    body = ' '.join(m.value for m in app.markdown)
    assert 'twelve credit hours' in body
    go(app, 'Chat')                                                     # history survives a re-render
    assert any('twelve credit hours' in m.value for m in app.markdown)
    go(app, 'Sources')
    assert any('registration.txt' in e.label for e in app.expander)
    go(app, 'Agent Activity')
    steps = [str(v) for df in app.dataframe for v in df.value.get('Step', [])]
    assert any('route' in s for s in steps) and any('generate' in s for s in steps)
    assert {m.label for m in app.metric} >= {'Outcome', 'Route', 'Duration', 'LLM calls'}


def test_clarification_and_empty_state_for_sources(make_app):
    app = make_app(seeded=True)
    go(app, 'Sources')
    assert 'No answers yet' in ' '.join(i.value for i in app.info)
    go(app, 'Chat')
    app.chat_input[0].set_value('Help me').run()
    assert not app.exception and any('Which topic?' in m.value for m in app.markdown)


def test_settings_save_and_validation_error(app, tmp_path):
    go(app, 'Retrieval Settings')
    inputs = {n.label: n for n in app.number_input}
    inputs['Candidates per search (top-k)'].set_value(7)
    app.button[0].click().run()
    assert 'Settings saved' in ' '.join(s.value for s in app.success)
    assert reopen(tmp_path).get_settings()['top_k'] == 7
    go(app, 'Retrieval Settings')
    inputs = {n.label: n for n in app.number_input}
    inputs['Chunk size (characters)'].set_value(300)
    inputs['Chunk overlap (characters)'].set_value(300)             # overlap must be smaller than size
    app.button[0].click().run()
    assert 'not saved' in ' '.join(e.value for e in app.error)
    assert reopen(tmp_path).get_settings()['chunk_overlap'] != 300


def test_evaluation_screen_runs_and_saves_a_small_evaluation(app, tmp_path, monkeypatch):
    monkeypatch.setenv('KB_EVAL_DIR', str(tmp_path / 'eval_out'))
    app = go(app, 'Evaluation')
    assert any('No saved results' in i.value for i in app.info)
    app.multiselect[0].set_value(['answerable', 'ambiguous'])
    app.slider[0].set_value(1)
    [b for b in app.button if b.label == 'Run evaluation'][0].click().run()
    assert not app.exception, [e.value for e in app.exception]
    saved = json.loads((tmp_path / 'eval_out' / 'latest.json').read_text())
    assert len(saved['records']) == 6 and {r['system'] for r in saved['records']} == set(gh_systems())
    assert (tmp_path / 'eval_out' / 'latest.md').exists()
    assert any(h.value == 'Comparison' for h in app.subheader)
    assert reopen(tmp_path).kb_stats()['documents'] == 20                 # evaluation corpus was indexed


def gh_systems():
    from kbai.evaluation import SYSTEMS
    return SYSTEMS


def test_saved_results_are_displayed(make_app, tmp_path):
    from kbai import evaluation
    reopened = reopen(tmp_path)
    reopened.add_files(DOCS)
    qs = [{'id': 'q1', 'category': 'answerable', 'question': 'How many credit hours does probation allow?', 'history': [],
           'reference_answer': 'Twelve.', 'key_facts': [['twelve']], 'expected_sources': ['registration.txt'],
           'expected_behavior': 'answer'}]
    results = evaluation.evaluate(qs, reopened.evaluation_context())
    app = make_app()
    app.session_state['eval_results'] = results
    go(app, 'Evaluation')
    assert any(h.value == 'Comparison' for h in app.subheader)
    assert any(s.value == 'Correct' for s in app.success)
    assert any(e.value == 'Incorrect' for e in app.error)             # the Direct LLM double cannot answer
