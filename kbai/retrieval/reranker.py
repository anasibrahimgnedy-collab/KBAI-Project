"""Rerank candidate evidence and enforce an evidence-text character budget."""
import numpy as np


DEFAULT_RERANKER = 'cross-encoder/ms-marco-MiniLM-L6-v2'


class Reranker:
    def __init__(self, model_name=DEFAULT_RERANKER, scorer=None):
        self.model_name = model_name
        self._scorer = scorer
        self._model = None

    def _score(self, pairs):
        # A scorer can be injected for independent tests.
        if self._scorer is not None:
            scores = self._scorer(pairs)
        else:
            if self._model is None:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
            scores = self._model.predict(pairs, show_progress_bar=False)
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (len(pairs),) or not np.all(np.isfinite(scores)):
            raise ValueError('Reranker must return one finite score per pair.')
        return scores

    def rerank(self, query, evidence, top_n=5, context_budget=6000, subquestions=None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Query must be a nonempty string.')
        if type(top_n) is not int or top_n < 1:
            raise ValueError('top_n must be a positive integer.')
        if type(context_budget) is not int or context_budget < 1:
            raise ValueError('context_budget must be a positive integer.')
        questions = [query] if subquestions is None or subquestions == [] else subquestions
        if not isinstance(questions, list) or any(not isinstance(q, str) or not q.strip() for q in questions):
            raise ValueError('Subquestions must be a list of nonempty strings.')
        questions = list(dict.fromkeys(q.strip() for q in questions))

        # Remove repeated chunk IDs before scoring. Exact duplicate text is
        # removed after scoring so that the strongest candidate is retained.
        unique = {}
        for chunk in evidence:
            cid, text = chunk['chunk_id'], chunk['text']
            if not isinstance(cid, str) or not cid.strip() or not isinstance(text, str):
                raise ValueError('Invalid chunk ID or text.')
            if text.strip() and cid not in unique:
                unique[cid] = chunk
        candidates = list(unique.values())
        if not candidates:
            return []

        pairs = [(q, c['text']) for q in questions for c in candidates]
        scores = self._score(pairs).reshape(len(questions), len(candidates))
        ranked = []
        for i, chunk in enumerate(candidates):
            ranked.append({**chunk, 'rerank_score': float(scores[:, i].max()),
                           'subquestion_scores': {q: float(scores[j, i]) for j, q in enumerate(questions)}})
        ranked.sort(key=lambda c: (-c['rerank_score'], c['chunk_id']))

        selected, seen_text, seen_ids = [], set(), set()
        remaining = context_budget

        def select(chunk):
            nonlocal remaining
            key = ' '.join(chunk['text'].casefold().split())
            size = len(chunk['text'])
            if len(selected) >= top_n or size > remaining or key in seen_text or chunk['chunk_id'] in seen_ids:
                return False
            selected.append(chunk)
            seen_text.add(key)
            seen_ids.add(chunk['chunk_id'])
            remaining -= size
            return True

        # Give each subquestion a chance before filling the remaining slots.
        # Ranking scores alone cannot establish coverage; the Grader decides.
        if len(questions) > 1:
            for question in questions:
                by_question = sorted(ranked, key=lambda c: (-c['subquestion_scores'][question], c['chunk_id']))
                for chunk in by_question:
                    key = ' '.join(chunk['text'].casefold().split())
                    if key in seen_text or select(chunk):
                        break
        for chunk in ranked:
            if len(selected) >= top_n:
                break
            select(chunk)
        return sorted(selected, key=lambda c: (-c['rerank_score'], c['chunk_id']))

    def run(self, state):
        """Provisional shared-state contract; does not mutate input state."""
        try:
            evidence = self.rerank(state['query'], state['evidence'],
                                   state.get('rerank_top_n', 5),
                                   state.get('context_budget', 6000),
                                   state.get('subquestions'))
            return {'status': 'ok', 'evidence': evidence,
                    'context_chars': sum(len(c['text']) for c in evidence), 'error': None}
        except Exception as exc:
            return {'status': 'error', 'evidence': [], 'context_chars': 0, 'error': str(exc)}
