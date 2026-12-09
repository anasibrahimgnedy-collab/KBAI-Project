import json

import pytest

from kbai.kb import KnowledgeBase, create_embedder
from kbai.retrieval.retriever import Retriever
from kbai.retrieval.reranker import Reranker
from kbai.retrieval.grader import Grader


def chunk(cid, text, score=0.5):
    return {'chunk_id': cid, 'doc_id': 'doc-' + cid, 'doc_name': cid + '.txt',
            'page': 1, 'pages': [1], 'text': text, 'score': score}


@pytest.fixture
def evidence():
    return [chunk('a', 'The library lends books.'),
            chunk('b', 'Academic probation limits registration to 12 credits.'),
            chunk('c', 'Probation ends when CGPA reaches 2.0.')]


def scorer(pairs):
    # Deterministic test double, not a pretrained reranking model.
    return [9.0 if ('credits' in q and '12 credits' in t) or
            ('CGPA' in q and 'CGPA' in t) else -1.0 for q, t in pairs]


def reply(*items):
    return json.dumps({'assessments': list(items)})


def assessment(i, covered, ids, missing=''):
    return {'id': i, 'covered': covered, 'chunk_ids': ids, 'missing_information': missing}


def test_rerank_order_and_metadata(evidence):
    result = Reranker(scorer=scorer).rerank('How many credits?', evidence, top_n=2)
    assert result[0]['chunk_id'] == 'b'
    assert len(result) == 2
    assert result[0]['rerank_score'] == 9.0
    assert result[0]['score'] == evidence[1]['score']
    assert result[0]['page'] == 1
    assert 'rerank_score' not in evidence[1]


def test_deduplication(evidence):
    duplicate = chunk('d', ' ACADEMIC probation limits registration to 12 credits. ')
    result = Reranker(scorer=scorer).rerank('How many credits?', evidence + [evidence[1], duplicate])
    assert len(result) == 3
    assert len({c['chunk_id'] for c in result}) == 3


def test_budget(evidence):
    result = Reranker(scorer=scorer).rerank('How many credits?', evidence, context_budget=len(evidence[1]['text']))
    assert [c['chunk_id'] for c in result] == ['b']
    assert sum(len(c['text']) for c in result) <= len(evidence[1]['text'])


def test_multi_question_reranking(evidence):
    result = Reranker(scorer=scorer).rerank('Probation?', evidence, top_n=2,
                                           subquestions=['How many credits?', 'What CGPA?'])
    assert {c['chunk_id'] for c in result} == {'b', 'c'}
    assert result[0]['subquestion_scores'] == {'How many credits?': 9.0, 'What CGPA?': -1.0}


def test_empty_evidence():
    def unused(_):
        pytest.fail('Model should not be called with empty evidence')
    assert Reranker(scorer=unused).rerank('credits?', []) == []
    result = Grader(unused).grade('credits?', [])
    assert not result['sufficient'] and result['missing_information'] == ['credits?']


@pytest.mark.parametrize('settings', [{'rerank_top_n': 0}, {'context_budget': -1}, {'subquestions': 'bad'}])
def test_rerank_invalid_settings(evidence, settings):
    assert Reranker(scorer=scorer).run({'query': 'credits?', 'evidence': evidence, **settings})['status'] == 'error'


def test_invalid_rerank_scores(evidence):
    result = Reranker(scorer=lambda pairs: [float('nan')] * len(pairs)).run({'query': 'credits?', 'evidence': evidence})
    assert result['status'] == 'error'


def test_grade_sufficient(evidence):
    grader = Grader(lambda prompt: reply(assessment(0, True, ['b']), assessment(1, True, ['c'])))
    result = grader.grade('Probation?', evidence, ['How many credits?', 'What CGPA?'])
    assert result['sufficient']
    assert result['accepted_evidence'] == evidence[1:]
    assert result['missing_information'] == []


def test_grade_partial(evidence):
    grader = Grader(lambda prompt: reply(assessment(0, True, ['b']), assessment(1, False, [], 'CGPA threshold')))
    result = grader.grade('Probation?', evidence[:2], ['How many credits?', 'What CGPA?'])
    assert not result['sufficient']
    assert result['accepted_evidence'] == [evidence[1]]
    assert result['missing_information'] == ['CGPA threshold']


def test_grade_irrelevant(evidence):
    result = Grader(lambda prompt: reply(assessment(0, False, [], 'Registration limit'))).grade('credits?', evidence[:1])
    assert not result['sufficient'] and not result['accepted_evidence']


@pytest.mark.parametrize('raw', ['not json', reply(assessment(0, True, ['fake'])),
                                 reply(assessment(0, True, [])), reply(assessment(0, False, [])),
                                 reply(assessment(0, 'true', ['b'])), reply(),
                                 reply(assessment(0, True, ['b']), assessment(0, True, ['b']))])
def test_invalid_grader_output(evidence, raw):
    result = Grader(lambda prompt: raw).run({'query': 'credits?', 'evidence': evidence})
    assert result['status'] == 'error' and not result['sufficient'] and not result['accepted_evidence']


def test_end_to_end(tmp_path):
    kb = KnowledgeBase(tmp_path, embedder=create_embedder('hash'))
    for name, text in [('registration.txt', 'Academic probation limits registration to 12 credits.'),
                       ('library.txt', 'The library lends books.')]:
        assert kb.add_document(name, text.encode()).status == 'indexed'
    state = {'query': 'How many credits for academic probation?', 'top_k': 2}
    retrieved = Retriever(kb).run(state)
    assert retrieved['status'] == 'ok'
    reranked = Reranker(scorer=scorer).run({**state, 'evidence': retrieved['evidence']})
    assert reranked['status'] == 'ok'
    def mock_llm(prompt):
        payload = json.loads(prompt.split('\nData:\n', 1)[1])
        ids = [c['chunk_id'] for c in payload['evidence'] if '12 credits' in c['text']]
        return reply(assessment(0, bool(ids), ids, '' if ids else 'Credit limit'))
    graded = Grader(mock_llm).run({**state, 'evidence': reranked['evidence']})
    assert graded['sufficient']
    assert graded['accepted_evidence'][0]['doc_name'] == 'registration.txt'
    assert kb.chunk_exists(graded['accepted_evidence'][0]['chunk_id'])


def test_uncovered_blank_citation(evidence):
    grader = Grader(lambda prompt: reply(assessment(0, False, [''], 'Replacement ID cost')))
    result = grader.grade('Replacement ID cost?', evidence)
    assert result['status'] == 'ok' and not result['sufficient']
    assert result['accepted_evidence'] == []
    assert result['assessments'][0]['chunk_ids'] == []


def test_missing_information_placeholder(evidence):
    grader = Grader(lambda prompt: reply(assessment(0, True, ['b']), assessment(1, False, [], 'false')))
    result = grader.grade('Probation?', evidence, ['How many credits?', 'Replacement ID cost?'])
    assert result['missing_information'] == ['Replacement ID cost?']
    assert not result['sufficient'] and result['accepted_evidence'] == [evidence[1]]


@pytest.mark.parametrize('item', [assessment(0, True, ['']), assessment(0, False, ['unknown'], 'Missing')])
def test_citation_validation_still_strict(evidence, item):
    result = Grader(lambda prompt: reply(item)).run({'query': 'credits?', 'evidence': evidence})
    assert result['status'] == 'error' and not result['sufficient'] and not result['accepted_evidence']


def test_reranker_preserves_subquestion_diversity():
    candidates = [chunk('a', 'First answer'), chunk('b', 'Another first answer'), chunk('c', 'Second answer')]
    scores = {('first?', 'First answer'): 10, ('first?', 'Another first answer'): 9,
              ('second?', 'Second answer'): 4}
    result = Reranker(scorer=lambda pairs: [scores.get(p, -3) for p in pairs]).rerank(
        'both?', candidates, top_n=2, subquestions=['first?', 'second?'])
    assert [c['chunk_id'] for c in result] == ['a', 'c']


def test_missing_subquestion_for_retry(evidence):
    result = Grader(lambda prompt: reply(assessment(0, True, ['b']), assessment(1, False, [], 'Threshold'))).grade(
        'Both?', evidence, ['How many credits?', 'When does probation end?'])
    assert result['missing_subquestions'] == ['When does probation end?']
    assert result['missing_information'] == ['Threshold']


@pytest.mark.parametrize('subquestions', ['', False, {}, 0])
def test_invalid_subquestion_type(evidence, subquestions):
    state = {'query': 'credits?', 'evidence': evidence, 'subquestions': subquestions}
    assert Reranker(scorer=scorer).run(state)['status'] == 'error'
    assert Grader(lambda p: reply()).run(state)['status'] == 'error'
