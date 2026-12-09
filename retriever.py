"""Semantic, TF-IDF and hybrid retrieval over the KnowledgeBase interface."""
from collections import Counter
import math
import re


def tokenize(text):
    return re.findall(r"\w+", text.casefold())


def tfidf_search(chunks, query, top_k):
    """Rank documents by cosine similarity of their TF-IDF vectors."""
    counts = [Counter(tokenize(chunk['text'])) for chunk in chunks]
    query_counts = Counter(tokenize(query))
    if not counts or not query_counts:
        return []

    # Count how many chunks contain each term, not its total occurrences.
    df = Counter(term for count in counts for term in count)
    n = len(counts)
    idf = {term: math.log((n + 1) / (freq + 1)) + 1
           for term, freq in df.items()}

    def vector(count):
        return {term: freq * idf[term] for term, freq in count.items()
                if term in idf}

    def norm(v):
        return math.sqrt(sum(value ** 2 for value in v.values()))

    q = vector(query_counts)
    q_norm = norm(q)
    if not q_norm:
        return []

    results = []
    for chunk, count in zip(chunks, counts):
        v = vector(count)
        v_norm = norm(v)
        score = (sum(value * v.get(term, 0) for term, value in q.items())
                 / (q_norm * v_norm)) if v_norm else 0.0
        if score > 0:
            results.append({**chunk, 'score': score})
    return sorted(results, key=lambda c: (-c['score'], c['chunk_id']))[:top_k]


def reciprocal_rank_fusion(semantic, keyword, top_k, rank_constant=60):
    """Fuse rankings without assuming cosine and TF-IDF scores are comparable."""
    merged = {}
    for method, results in [('semantic', semantic), ('keyword', keyword)]:
        seen = set()
        for rank, chunk in enumerate(results, start=1):
            cid = chunk['chunk_id']
            if cid in seen:
                continue
            seen.add(cid)
            if cid not in merged:
                merged[cid] = {**chunk, 'score': 0.0,
                               'semantic_score': None, 'keyword_score': None}
            merged[cid]['score'] += 1 / (rank_constant + rank)
            merged[cid][method + '_score'] = chunk['score']
    return sorted(merged.values(), key=lambda c: (-c['score'], c['chunk_id']))[:top_k]


class Retriever:
    def __init__(self, kb):
        self.kb = kb

    def search(self, query, top_k=5, mode='hybrid'):
        if not isinstance(query, str):
            raise ValueError('Query must be a string.')
        if type(top_k) is not int or top_k < 1:
            raise ValueError('top_k must be a positive integer.')
        if mode not in ('semantic', 'keyword', 'hybrid'):
            raise ValueError('Mode must be semantic, keyword or hybrid.')
        if not query.strip():
            return []
        # Reuse the same embedder and reject a known stale index.
        stats = self.kb.stats()
        expected_chunks = sum(d.num_chunks for d in self.kb.list_documents()
                              if d.status == 'indexed')
        if stats['needs_rebuild'] or stats['chunks'] != expected_chunks:
            raise ValueError('Knowledge base needs rebuilding before retrieval.')
        if mode == 'keyword':
            return tfidf_search(self.kb.get_chunks(), query, top_k)
        if mode == 'semantic':
            return self.kb.semantic_search(query, top_k)

        # Retrieve a larger candidate pool before fusing the rankings.
        candidate_k = 2 * top_k
        semantic = self.kb.semantic_search(query, candidate_k)
        # Zero/negative cosine matches contribute no positive semantic evidence.
        semantic = [c for c in semantic if math.isfinite(c['score']) and c['score'] > 0]
        keyword = tfidf_search(self.kb.get_chunks(), query, candidate_k)
        return reciprocal_rank_fusion(semantic, keyword, top_k)

    def run(self, state):
        """Provisional agent contract; align field names with the Supervisor."""
        try:
            query = state['query']
            mode = state.get('retrieval_mode', 'hybrid')
            top_k = state.get('top_k', 5)
            evidence = self.search(query, top_k, mode)
            return {'status': 'ok', 'query': query, 'mode': mode,
                    'evidence': evidence, 'error': None}
        except Exception as exc:
            return {'status': 'error', 'evidence': [], 'error': str(exc)}
