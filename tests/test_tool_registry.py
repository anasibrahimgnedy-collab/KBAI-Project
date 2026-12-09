import json

import pytest

from kbai.kb import KnowledgeBase, create_embedder
from kbai.retrieval.retriever import Retriever
from kbai.orchestration.tool_registry import Param, ToolRegistry, build_retrieval_registry


@pytest.fixture
def registry():
    reg = ToolRegistry()
    reg.register('add', lambda a, b=1: a + b, {
        'a': Param('integer', min=0, max=100),
        'b': Param('integer', required=False, default=1)}, 'Add two numbers.')
    reg.register('shout', lambda text, mode='loud': text.upper(), {
        'text': Param('string', nonempty=True),
        'mode': Param('string', required=False, default='loud', choices=('loud', 'quiet'))})
    return reg


def test_valid_call_applies_defaults(registry):
    assert registry.call('add', {'a': 2}) == {'status': 'ok', 'tool': 'add', 'result': 3, 'error': None}
    assert registry.call('add', {'a': 2, 'b': 5})['result'] == 7


@pytest.mark.parametrize('params,field', [
    ({}, 'a'), ({'a': 'x'}, 'a'), ({'a': True}, 'a'), ({'a': 1.5}, 'a'), ({'a': -1}, 'a'),
    ({'a': 101}, 'a'), ({'a': 1, 'zzz': 2}, 'zzz'), ({'a': 1, 'b': 'x'}, 'b')])
def test_invalid_params_are_structured_errors(registry, params, field):
    result = registry.call('add', params)
    assert result['status'] == 'error' and result['result'] is None
    assert result['error']['code'] == 'invalid_params' and result['error']['field'] == field
    assert result['error']['message']


def test_string_and_choice_validation(registry):
    assert registry.call('shout', {'text': 'hi'})['result'] == 'HI'
    for params in ({'text': '   '}, {'text': 5}, {'text': 'x', 'mode': 'weird'}):
        assert registry.call('shout', params)['error']['code'] == 'invalid_params'


def test_unknown_tool_and_non_dict_params(registry):
    assert registry.call('nope', {})['error']['code'] == 'unknown_tool'
    assert registry.call('add', [1, 2])['error']['code'] == 'invalid_params'


def test_tool_exception_and_reported_error():
    reg = ToolRegistry()
    reg.register('boom', lambda: 1 / 0)
    reg.register('soft', lambda: {'status': 'error', 'error': 'index is stale'})
    assert reg.call('boom')['error']['code'] == 'tool_failed'
    soft = reg.call('soft')
    assert soft['error'] == {'code': 'tool_error', 'message': 'index is stale', 'field': None}


def test_registration_rules(registry):
    with pytest.raises(ValueError):
        registry.register('add', lambda: 0)
    with pytest.raises(ValueError):
        registry.register('Bad-Name', lambda: 0)
    with pytest.raises(TypeError):
        registry.register('x', 'not callable')
    with pytest.raises(TypeError):
        registry.register('y', lambda: 0, {'p': 'integer'})
    with pytest.raises(ValueError):
        Param('float')


def test_describe_is_json_serializable(registry):
    schemas = registry.describe()
    json.dumps(schemas)
    assert [s['name'] for s in schemas] == ['add', 'shout'] == registry.names()
    assert schemas[0]['params']['a'] == {'type': 'integer', 'required': True, 'description': '',
                                         'min': 0, 'max': 100}


def test_retrieval_tool_with_real_knowledge_base(tmp_path):
    kb = KnowledgeBase(tmp_path, embedder=create_embedder('hash'))
    kb.add_document('registration.txt', b'Academic probation limits registration to twelve credit hours.')
    reg = build_retrieval_registry(Retriever(kb), kb)
    ok = reg.call('retrieve', {'query': 'academic probation credit hours', 'top_k': 2})
    assert ok['status'] == 'ok' and ok['result']['status'] == 'ok'
    chunk = ok['result']['evidence'][0]
    assert chunk['doc_name'] == 'registration.txt'
    assert reg.call('get_chunk', {'chunk_id': chunk['chunk_id']})['result']['chunk_id'] == chunk['chunk_id']
    assert reg.call('get_chunk', {'chunk_id': 'missing'})['error']['code'] == 'tool_error'
    for params in ({'query': ''}, {'query': 'x', 'top_k': 0}, {'query': 'x', 'retrieval_mode': 'fuzzy'},
                   {'query': 'x', 'top_k': True}):
        assert reg.call('retrieve', params)['error']['code'] == 'invalid_params'


def test_retrieval_tool_reports_stale_index(tmp_path):
    kb = KnowledgeBase(tmp_path, embedder=create_embedder('hash'))
    kb.add_document('a.txt', b'Some indexed text about libraries.')
    kb.needs_rebuild = True
    result = build_retrieval_registry(Retriever(kb)).call('retrieve', {'query': 'libraries'})
    assert result['error']['code'] == 'tool_error' and 'rebuild' in result['error']['message']
