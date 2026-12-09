import numpy as np
import pytest

from kbai.kb import KnowledgeBase, create_embedder
from kbai.retrieval.retriever import Retriever, reciprocal_rank_fusion


@pytest.fixture
def kb(tmp_path):
    base = KnowledgeBase(tmp_path, embedder=create_embedder('hash'))
    docs = {
        'registration.txt': 'Academic probation limits registration to twelve credit hours.',
        'library.txt': 'The library opens at eight and lends books to students.',
        'training.txt': 'Internship training requires a supervisor and a written report.',
    }
    for name, text in docs.items():
        assert base.add_document(name, text.encode()).status == 'indexed'
    return base


@pytest.mark.parametrize('mode', ['semantic', 'keyword', 'hybrid'])
def test_search_modes(kb, mode):
    results = Retriever(kb).search('academic probation credit hours', 2, mode)
    assert results[0]['doc_name'] == 'registration.txt'
    assert len(results) <= 2
    for chunk in results:
        assert {'chunk_id', 'doc_id', 'doc_name', 'page', 'pages', 'text', 'score'} <= chunk.keys()
        assert kb.chunk_exists(chunk['chunk_id'])


@pytest.mark.parametrize('mode', ['semantic', 'keyword', 'hybrid'])
def test_empty_query(kb, mode):
    assert Retriever(kb).search('   ', mode=mode) == []


def test_keyword_no_match(kb):
    assert Retriever(kb).search('telescopes', mode='keyword') == []


def test_fusion_merges_ids():
    a, b, c = [{'chunk_id': i, 'score': 0.9} for i in ['a', 'b', 'c']]
    results = reciprocal_rank_fusion([a, b], [c, b], 3)
    assert results[0]['chunk_id'] == 'b'
    assert len({r['chunk_id'] for r in results}) == 3


def test_deletion(kb):
    doc = next(d for d in kb.list_documents() if d.name == 'registration.txt')
    kb.remove_document(doc.doc_id)
    for mode in ['semantic', 'keyword', 'hybrid']:
        assert all(c['doc_id'] != doc.doc_id for c in Retriever(kb).search('probation', mode=mode))


def test_stale_index(kb):
    kb.needs_rebuild = True
    result = Retriever(kb).run({'query': 'probation'})
    assert result['status'] == 'error'
    assert 'rebuild' in result['error']


def test_invalid_settings(kb):
    retriever = Retriever(kb)
    for state in [{'query': 'test', 'top_k': 0}, {'query': 'test', 'retrieval_mode': 'bad'}, {}]:
        assert retriever.run(state)['status'] == 'error'


def test_zero_vector(kb, monkeypatch):
    monkeypatch.setattr(kb.embedder, 'embed', lambda texts: np.zeros((len(texts), 512)))
    retriever = Retriever(kb)
    assert retriever.search('probation', mode='semantic') == []
    assert retriever.search('probation', mode='hybrid')[0]['doc_name'] == 'registration.txt'


def test_empty_index(tmp_path):
    kb = KnowledgeBase(tmp_path, embedder=create_embedder('hash'))
    for mode in ['semantic', 'keyword', 'hybrid']:
        assert Retriever(kb).search('probation', mode=mode) == []


def test_missing_index_files(kb):
    (kb.data_dir / 'index' / 'vectors.npy').unlink()
    reopened = KnowledgeBase(kb.data_dir, embedder=create_embedder('hash'))
    result = Retriever(reopened).run({'query': 'probation'})
    assert result['status'] == 'error' and 'rebuilding' in result['error']
