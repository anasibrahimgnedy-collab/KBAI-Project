"""Supervisor: owns the shared state, picks the next step at runtime, enforces
retry limits, handles failures and records execution events.

Workflow (see TASK3_HANDOFF.md for the diagram):
  route -> clarify: stop | general: generate -> verify
        -> knowledge: [followup rewrite] -> [plan if complex] -> retrieve* -> rerank -> grade
             insufficient -> rewrite -> retrieve* -> rerank -> grade   (bounded rounds)
             sufficient   -> generate -> verify -> pass | revise (bounded) | retrieve more
Every loop is bounded by config limits plus a global step cap.
"""
from __future__ import annotations

import copy
import time
from typing import NamedTuple

from kbai.agents.agent_base import clean_history, normalize_query
from kbai.orchestration.shared_state import OrchestratorConfig, SharedState

ROUTES = ('general', 'knowledge', 'clarify')
VERDICTS = ('pass', 'revise', 'retrieve_more')
REQUIRED_AGENTS = ('router', 'planner', 'rewriter', 'reranker', 'grader', 'generator', 'verifier')
MODE_ORDER = ('hybrid', 'semantic', 'keyword')       # alternative strategies on a retry
MAX_QUESTION_CHARS = 2000


class Step(NamedTuple):
    name: str                      # route | followup | plan | retrieve | rerank | grade |
    reason: str                    # retry_rewrite | generate | verify | stop
    outcome: str | None = None     # for 'stop': the final status
    code: str | None = None        # for 'stop': machine-readable reason


def _plain(value):
    """Convert numpy scalars/tuples so results are JSON-serializable."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if type(value).__module__ == 'numpy' and hasattr(value, 'tolist'):
        return value.tolist()
    return value


def _is_chunk(c):
    return isinstance(c, dict) and isinstance(c.get('chunk_id'), str) and isinstance(c.get('text'), str)


def _str_list(value):
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


# ------------------------------------------------------------ validators
# Agents are duck-typed, so the Supervisor re-checks every field it relies on.
def _v_route(r):
    if r.get('route') not in ROUTES:
        raise ValueError('Router returned an invalid route.')
    if type(r.get('is_follow_up', False)) is not bool or r.get('complexity', 'simple') not in ('simple', 'complex'):
        raise ValueError('Router returned invalid follow-up/complexity fields.')
    if r['route'] == 'clarify' and not (isinstance(r.get('clarification_question'), str)
                                        and r['clarification_question'].strip()):
        raise ValueError('Router chose clarify without a clarification question.')


def _v_followup(r):
    if type(r.get('needs_clarification', False)) is not bool:
        raise ValueError('Rewriter returned an invalid needs_clarification.')
    key = 'clarification_question' if r.get('needs_clarification') else 'standalone_question'
    if not isinstance(r.get(key), str) or not r[key].strip():
        raise ValueError(f'Rewriter returned an empty {key}.')


def _v_plan(r):
    if r.get('complexity') not in ('simple', 'complex') or not _str_list(r.get('subquestions')):
        raise ValueError('Planner returned invalid complexity/subquestions.')
    plan = r.get('retrieval_plan')
    if not isinstance(plan, list) or not plan or any(
            not isinstance(p, dict) or not isinstance(p.get('query'), str) or not p['query'].strip()
            for p in plan):
        raise ValueError('Planner returned an invalid retrieval plan.')
    if r['complexity'] == 'complex' and len(r['subquestions']) < 2:
        raise ValueError('A complex plan needs at least two subquestions.')


def _v_retrieve(r):
    if not isinstance(r.get('evidence'), list) or not all(_is_chunk(c) for c in r['evidence']):
        raise ValueError('Retriever returned invalid evidence.')


def _v_rerank(r):
    _v_retrieve(r)


def _v_grade(r):
    if (type(r.get('sufficient')) is not bool or not isinstance(r.get('accepted_evidence'), list)
            or not all(_is_chunk(c) for c in r['accepted_evidence'])
            or not _str_list(r.get('missing_subquestions')) or not _str_list(r.get('missing_information'))):
        raise ValueError('Grader returned an invalid result.')


def _v_retry(r):
    q = r.get('queries')
    if not isinstance(q, list) or any(not isinstance(i, dict) or not isinstance(i.get('query'), str)
                                      or not i['query'].strip() for i in q):
        raise ValueError('Rewriter returned invalid queries.')


def _v_generate(r):
    if not isinstance(r.get('answer'), str) or not r['answer'].strip():
        raise ValueError('Generator returned an empty answer.')
    if not _str_list(r.get('citations')) or type(r.get('grounded')) is not bool:
        raise ValueError('Generator returned invalid citations/grounded fields.')


def _v_verify(r):
    if r.get('verdict') not in VERDICTS:
        raise ValueError('Verifier returned an invalid verdict.')
    if not isinstance(r.get('reason', ''), str):
        raise ValueError('Verifier returned an invalid reason.')
    if r.get('missing_information') is not None and not _str_list(r['missing_information']):
        raise ValueError('Verifier returned invalid missing_information.')


class Supervisor:
    def __init__(self, agents, registry, kb=None, config=None, clock=None, wall_clock=None):
        """agents: dict with router, planner, rewriter, reranker, grader, generator, verifier
        (anything with run(dict) -> dict). registry: ToolRegistry containing 'retrieve'.
        kb: optional KnowledgeBase, used only for an overview and an empty-index check."""
        missing = [n for n in REQUIRED_AGENTS if not hasattr(agents.get(n), 'run')]
        if missing:
            raise ValueError(f'Missing agents: {missing}')
        if not registry.has('retrieve'):
            raise ValueError("The tool registry must provide a 'retrieve' tool.")
        self.agents, self.registry, self.kb = dict(agents), registry, kb
        self.config = config or OrchestratorConfig()
        self._clock = clock or time.perf_counter
        self._wall = wall_clock or time.time

    # ================================================================ public API
    def run(self, question, session_id=None, history=None, settings=None, on_event=None):
        """Answer one request. `history` comes from conversation memory (Task 4);
        `settings` overrides OrchestratorConfig fields for this run only. `on_event`
        receives each execution event as it is recorded (live Agent Activity view)."""
        state = SharedState(question=question if isinstance(question, str) else '',
                            session_id=session_id, started=self._clock(), listener=on_event)
        try:
            state.config = self.config.with_overrides(settings)
            state.history = clean_history(history)
        except ValueError as exc:
            return self._finish(state, 'failed', 'invalid_request', f'Invalid request: {exc}')
        state.question = state.question.strip()
        if not state.question:
            return self._finish(state, 'clarification_needed', 'empty_question',
                                'Please enter a question.')
        if len(state.question) > MAX_QUESTION_CHARS:
            return self._finish(state, 'clarification_needed', 'question_too_long',
                                f'Please shorten the question to {MAX_QUESTION_CHARS} characters or fewer.')
        state.kb_overview = self._overview()
        while state.final is None:
            if state.steps >= state.config.max_steps:
                self._record_decision(state, 'step_limit', f'Stopped after {state.steps} steps.')
                self._finish(state, 'failed', 'step_limit',
                             'The request could not be completed within the step limit.')
                break
            step = self.decide(state)
            state.steps += 1
            getattr(self, '_do_' + step.name)(state, step)
        return state.final

    def decide(self, state):
        """Pure transition function: the next step for the current state."""
        cfg = state.config
        if state.route is None:
            return Step('route', 'No route has been chosen yet.')
        if state.route == 'clarify':
            return Step('stop', 'The request needs clarification from the user.',
                        'clarification_needed', 'needs_clarification')
        if state.route == 'knowledge':
            if state.kb_overview is not None and state.kb_overview['documents'] == 0:
                return Step('stop', 'The knowledge base has no indexed documents.',
                            'insufficient_evidence', 'empty_knowledge_base')
            if state.is_follow_up and not state.followup_resolved:
                return Step('followup', 'The question refers to earlier conversation.')
            if not state.plan_done:
                return Step('plan', 'Create the retrieval plan.')
            if state.pending:
                return Step('retrieve', f'{len(state.pending)} planned search(es) remaining.')
            if state.needs_rerank:
                return Step('rerank', 'New candidates need reranking.')
            if state.needs_grade:
                return Step('grade', 'Reranked evidence needs grading.')
            if state.need_more:
                if state.search_exhausted:
                    return Step('stop', 'No new query or retrieval strategy is left.',
                                'insufficient_evidence', 'search_exhausted')
                if state.rounds >= cfg.max_retrieval_rounds:
                    return Step('stop', f'Retrieval limit of {cfg.max_retrieval_rounds} rounds reached.',
                                'insufficient_evidence', 'retrieval_limit')
                return Step('retry_rewrite', 'More evidence is needed; reformulate the search.')
            if state.grade is None:
                return Step('stop', 'The plan produced no search.', 'failed', 'no_retrieval_plan')
        # general route, or knowledge route with sufficient evidence
        if state.answer is None:
            return Step('generate', 'Evidence is sufficient.' if state.route == 'knowledge'
                        else 'General question: answer without documents.')
        if state.verification is None:
            return Step('verify', 'The answer needs verification.')
        if state.verification['verdict'] == 'pass':
            return Step('stop', 'The answer was verified.', 'answered', 'verified')
        if state.revisions > cfg.max_revisions:
            return Step('stop', f'Revision limit of {cfg.max_revisions} reached.',
                        'failed', 'revision_limit')
        return Step('generate', 'The Verifier requested a revision.')

    # ================================================================ step handlers
    def _do_stop(self, state, step):
        self._record_decision(state, step.code, step.reason)
        if step.outcome == 'clarification_needed':
            message = state.clarification_question or 'Could you clarify your question?'
        elif step.outcome == 'insufficient_evidence':
            message = self._insufficient_message(state, step.code)
        elif step.outcome == 'answered':
            message = state.answer['text']
        else:
            message = 'The request could not be completed: ' + step.reason
        self._finish(state, step.outcome, step.code, message)

    def _do_route(self, state, step):
        res = self._call(state, 'router', 'route', {
            'query': state.question, 'history': state.history, 'kb_overview': state.kb_overview},
            _v_route)
        if res is None:
            return self._failed(state, 'route', 'router')
        state.route = res['route']
        state.route_summary = str(res.get('summary', ''))
        state.is_follow_up = res.get('is_follow_up', False) and bool(state.history)
        state.complexity_hint = res.get('complexity', 'simple') if state.route == 'knowledge' else 'simple'
        state.clarification_question = res.get('clarification_question', '') if state.route == 'clarify' else ''
        self._record_decision(state, 'route_' + state.route, state.route_summary or step.reason)

    def _do_followup(self, state, step):
        res = self._call(state, 'rewriter', 'followup', {
            'mode': 'followup', 'query': state.question, 'history': state.history}, _v_followup)
        if res is None:
            return self._failed(state, 'followup', 'rewriter')
        state.followup_resolved = True
        if res.get('needs_clarification'):
            state.route, state.clarification_question = 'clarify', res['clarification_question'].strip()
            self._record_decision(state, 'followup_unresolved', 'The follow-up reference cannot be resolved.')
        else:
            state.standalone_question = res['standalone_question'].strip()
            self._record_decision(state, 'followup_resolved', str(res.get('summary', '')) or step.reason)

    def _do_plan(self, state, step):
        if state.complexity_hint != 'complex':
            self._record_decision(state, 'planner_skipped',
                                  'Router judged the question simple: one search for the question.')
            plan = {'complexity': 'simple', 'subquestions': [],
                    'retrieval_plan': [{'subquestion': None, 'query': state.search_question}]}
        else:
            plan = self._call(state, 'planner', 'plan', {
                'query': state.search_question, 'kb_overview': state.kb_overview,
                'max_subquestions': state.config.max_subquestions}, _v_plan)
            if plan is None:
                return self._failed(state, 'plan', 'planner')
            self._record_decision(state, 'plan_' + plan['complexity'], str(plan.get('summary', '')) or step.reason)
        state.complexity = plan['complexity']
        state.subquestions = list(plan['subquestions'])
        state.retrieval_plan = copy.deepcopy(plan['retrieval_plan'])
        state.plan_done = True
        self._start_round(state, [{'query': p['query'].strip(), 'subquestion': p.get('subquestion')}
                                  for p in plan['retrieval_plan']])

    def _do_retrieve(self, state, step):
        item = state.pending[0]
        inputs = {'query': item['query'], 'retrieval_mode': item['mode'], 'top_k': state.config.top_k}
        res = self._call(state, 'retriever', 'retrieve', inputs, _v_retrieve, tool='retrieve')
        record = {'attempt': len(state.retrieval_attempts) + 1, 'round': item['round'],
                  'query': item['query'], 'mode': item['mode'], 'subquestion': item['subquestion'],
                  'top_k': inputs['top_k']}
        if res is None:
            state.retrieval_attempts.append({**record, 'status': 'error', 'num_results': 0,
                                             'chunk_ids': [], 'error': state.errors[-1]['message']})
            return self._failed(state, 'retrieve', 'retriever')
        state.retrieval_attempts.append({**record, 'status': 'ok', 'num_results': len(res['evidence']),
                                         'chunk_ids': [c['chunk_id'] for c in res['evidence']], 'error': None})
        for chunk in res['evidence']:
            state.candidates.setdefault(chunk['chunk_id'], chunk)
        state.tried.add((normalize_query(item['query']), item['mode']))
        state.tried_queries.append({'query': item['query'], 'mode': item['mode']})
        state.pending.pop(0)
        if not state.pending:
            state.needs_rerank = True

    def _do_rerank(self, state, step):
        cfg = state.config
        res = self._call(state, 'reranker', 'rerank', {
            'query': state.search_question, 'evidence': list(state.candidates.values()),
            'subquestions': state.subquestions, 'rerank_top_n': cfg.rerank_top_n,
            'context_budget': cfg.context_budget}, _v_rerank)
        if res is None:
            return self._failed(state, 'rerank', 'reranker')
        ranked = list(res['evidence'])
        # Keep evidence accepted in earlier rounds so a retry cannot lose covered subquestions.
        used = sum(len(c['text']) for c in ranked)
        have = {c['chunk_id'] for c in ranked}
        for cid, chunk in state.accepted_pool.items():
            if cid not in have and used + len(chunk['text']) <= cfg.context_budget:
                ranked.append(chunk)
                used += len(chunk['text'])
        state.ranked, state.grading_evidence = list(res['evidence']), ranked
        state.needs_rerank, state.needs_grade = False, True

    def _do_grade(self, state, step):
        res = self._call(state, 'grader', 'grade', {
            'query': state.search_question, 'evidence': state.grading_evidence,
            'subquestions': state.subquestions}, _v_grade)
        if res is None:
            return self._failed(state, 'grade', 'grader')
        state.needs_grade, state.grade = False, res
        accepted = res['accepted_evidence']
        for chunk in accepted:
            state.accepted_pool.setdefault(chunk['chunk_id'], chunk)
        if res['sufficient'] and accepted:
            state.accepted, state.need_more = accepted, None
            self._record_decision(state, 'evidence_sufficient', f'{len(accepted)} chunk(s) accepted.')
        else:
            state.accepted = accepted
            state.need_more = {'source': 'grader',
                               'missing_subquestions': list(res['missing_subquestions']),
                               'missing_information': list(res['missing_information'])
                               or ['No accepted evidence.']}
            self._record_decision(state, 'evidence_insufficient',
                                  f"{len(res['missing_subquestions']) or 1} question(s) not covered.")

    def _do_retry_rewrite(self, state, step):
        ctx = state.need_more
        res = self._call(state, 'rewriter', 'retry_rewrite', {
            'mode': 'retry', 'query': state.search_question,
            'missing_subquestions': ctx['missing_subquestions'],
            'missing_information': ctx['missing_information'],
            'queries_tried': list(state.tried_queries),
            'max_queries': state.config.max_rewrite_queries}, _v_retry)
        if res is None:
            return self._failed(state, 'retry_rewrite', 'rewriter')
        items = [{'query': q['query'].strip(), 'subquestion': q.get('subquestion')} for q in res['queries']]
        self._begin_retry(state, items, str(res.get('summary', '')))

    def _begin_retry(self, state, items, summary):
        """Start a new round with `items`; fall back to another retrieval mode if the
        rewriter produced nothing new; stop searching if neither is possible."""
        ctx, limit = state.need_more, state.config.max_rewrite_queries
        started = self._start_round(state, items, limit)
        source = 'rewritten queries'
        if not started:
            started = self._start_round(state, self._alternate_strategy(state, ctx), limit)
            source = 'another retrieval mode'
        if started:
            self._record_decision(state, 'retry_search', f'Round {state.rounds}: {started} search(es) with {source}. {summary}'.strip())
            state.need_more, state.grade = None, None
        else:
            state.search_exhausted = True
            self._record_decision(state, 'search_exhausted', 'No untried query or retrieval mode is left.')

    def _do_generate(self, state, step):
        knowledge = state.route == 'knowledge'
        previous = state.answer['text'] if state.answer else None
        res = self._call(state, 'generator', 'generate', {
            'query': state.search_question, 'route': state.route, 'history': state.history,
            'subquestions': state.subquestions, 'accepted_evidence': state.accepted if knowledge else [],
            'feedback': state.feedback, 'previous_answer': previous}, _v_generate)
        if res is None:
            return self._failed(state, 'generate', 'generator')
        if res.get('needs_more_evidence') is True:       # the model says the evidence does not answer it
            return self._register_verdict(
                state, 'retrieve_more', 'The Generator could not answer from the accepted evidence.',
                'generator', ['The accepted evidence does not answer the question.'])
        citations = list(dict.fromkeys(res['citations']))
        claims = res.get('claims') if isinstance(res.get('claims'), list) else []
        state.answer = {'text': res['answer'].strip(), 'citations': citations, 'grounded': res['grounded'],
                        'claims': claims}
        state.verification, state.feedback = None, None
        problem = self._citation_problem(state, citations, res['grounded'])
        if problem:                      # never forward an answer with invalid or invented sources
            self._register_verdict(state, 'revise', problem, 'supervisor')

    def _do_verify(self, state, step):
        res = self._call(state, 'verifier', 'verify', {
            'query': state.search_question, 'route': state.route, 'answer': state.answer['text'],
            'citations': state.answer['citations'],
            'accepted_evidence': state.accepted if state.route == 'knowledge' else [],
            'subquestions': state.subquestions}, _v_verify)
        if res is None:
            return self._failed(state, 'verify', 'verifier')
        self._register_verdict(state, res['verdict'], str(res.get('reason', '')).strip(),
                               'verifier', res.get('missing_information'))

    # ================================================================ helpers
    def _citation_problem(self, state, citations, grounded):
        if state.route == 'general':
            if grounded or citations:
                return 'A general-knowledge answer must be labeled not document-grounded and cite no documents.'
            return None
        accepted = {c['chunk_id'] for c in state.accepted}
        if not grounded or not citations:
            return 'A knowledge-base answer must be grounded and cite accepted evidence chunks.'
        unknown = [c for c in citations if c not in accepted]
        if unknown:
            return f'The answer cites chunk IDs that are not accepted evidence: {unknown[:3]}.'
        return None

    def _register_verdict(self, state, verdict, reason, source, missing=None):
        state.verification = {'verdict': verdict, 'reason': reason, 'source': source}
        self._record_decision(state, 'verdict_' + verdict, f'{source}: {reason}'.strip(': '))
        if verdict == 'revise':
            state.revisions += 1
            state.feedback = reason or 'Revise the answer.'
        elif verdict == 'retrieve_more':
            state.answer, state.verification, state.grade = None, None, None
            if state.route == 'general':     # the Verifier says documents are needed: reroute once
                state.route, state.rerouted = 'knowledge', True
                state.plan_done, state.rounds, state.search_exhausted = False, 0, False
                state.subquestions, state.retrieval_plan = [], []
                self._record_decision(state, 'reroute_to_knowledge',
                                      'The Verifier requested document evidence for a general question.')
            else:
                state.need_more = {'source': 'verifier', 'missing_subquestions': [],
                                   'missing_information': list(missing or []) or [reason or 'More evidence is needed.']}

    def _start_round(self, state, items, limit=None):
        """Queue searches that were not tried before; returns how many were queued."""
        queued = {(normalize_query(p['query']), p['mode']) for p in state.pending}
        added = []
        for item in items:
            mode = item.get('mode', state.config.retrieval_mode)
            key = (normalize_query(item['query']), mode)
            if not key[0] or key in state.tried or key in queued:
                continue
            if limit is not None and len(added) >= limit:
                break
            queued.add(key)
            added.append({'query': item['query'], 'mode': mode,
                          'subquestion': item.get('subquestion'), 'round': state.rounds + 1})
        if added:
            state.rounds += 1
            state.pending.extend(added)
        return len(added)

    def _alternate_strategy(self, state, ctx):
        targets = ctx['missing_subquestions'] or [state.search_question]
        items = []
        for target in targets:
            for mode in MODE_ORDER:
                if (normalize_query(target), mode) not in state.tried:
                    items.append({'query': target, 'mode': mode,
                                  'subquestion': target if target in state.subquestions else None})
                    break
        return items

    def _overview(self):
        if self.kb is None:
            return None
        try:
            indexed = [d for d in self.kb.list_documents() if d.status == 'indexed']
            return {'documents': len(indexed), 'names': [d.name for d in indexed]}
        except Exception:
            return None

    def _call(self, state, agent, step, inputs, validator, tool=None):
        """Run one agent (or registry tool), validate its result and record an event.
        Returns the validated result, or None after recording the failure."""
        attempt = state.failures.get(step, 0) + 1
        wall, begin = self._wall(), self._clock()
        result, error = None, None
        try:
            if tool:
                envelope = self.registry.call(tool, copy.deepcopy(inputs))
                if envelope['status'] != 'ok':
                    raise RuntimeError(f"{envelope['error']['code']}: {envelope['error']['message']}")
                result = envelope['result']
            else:
                result = self.agents[agent].run(copy.deepcopy(inputs))
            if not isinstance(result, dict) or result.get('status') not in ('ok', 'error'):
                raise ValueError('Agent returned a malformed result.')
            if result['status'] == 'error':
                raise RuntimeError(str(result.get('error') or 'Agent reported an error.'))
            validator(result)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            result = None
        duration = round((self._clock() - begin) * 1000, 3)
        state.agent_calls[agent] = state.agent_calls.get(agent, 0) + 1
        self._record_event(state, agent, step, attempt, wall, duration, result, error, inputs, tool)
        if error is not None:
            state.errors.append({'agent': agent, 'step': step, 'attempt': attempt, 'message': error})
            state.failures[step] = attempt
            return None
        state.failures[step] = 0
        return result

    def _failed(self, state, step, agent):
        """A step failed technically: retry it (bounded), then fall back or stop."""
        if state.failures[step] <= state.config.max_agent_retries:
            state.retries += 1
            self._record_decision(state, 'retry_agent',
                                  f'{agent} failed (attempt {state.failures[step]}); retrying.')
            return
        state.failures[step] = 0
        error = state.errors[-1]['message']
        if step == 'route':
            state.route, state.route_summary = 'knowledge', 'Router failed; defaulting to a document search.'
            return self._record_decision(state, 'router_fallback', state.route_summary)
        if step == 'followup':
            state.followup_resolved = True
            return self._record_decision(state, 'followup_fallback',
                                         'Rewriter failed; using the question as written.')
        if step == 'plan':
            state.complexity_hint = 'simple'
            return self._record_decision(state, 'planner_fallback',
                                         'Planner failed; using a single search for the question.')
        if step == 'retry_rewrite':
            self._record_decision(state, 'rewriter_fallback', 'Rewriter failed; trying another retrieval mode.')
            return self._begin_retry(state, [], '')
        self._record_decision(state, 'agent_failed', f'{agent} failed after retries: {error}')
        self._finish(state, 'failed', agent + '_failed', f'The {agent} step failed: {error}', agent=agent)

    def _record_decision(self, state, code, reason):
        state.decisions.append({'seq': len(state.decisions) + 1, 'after_event': len(state.events),
                                'decision': code, 'reason': reason})

    def _record_event(self, state, agent, step, attempt, wall, duration, result, error, inputs, tool):
        event = {'seq': len(state.events) + 1, 'agent': agent, 'step': step, 'attempt': attempt,
                 'tool': tool, 'status': 'error' if error else 'ok', 'started_at': wall,
                 'duration_ms': duration, 'summary': error if error else self._summarize(step, result, inputs),
                 'error': error}
        state.events.append(event)
        if state.listener:
            try:
                state.listener(copy.deepcopy(event))
            except Exception as exc:         # a UI callback must never break the workflow
                state.errors.append({'agent': 'listener', 'step': step, 'attempt': attempt,
                                     'message': str(exc) or type(exc).__name__})

    @staticmethod
    def _summarize(step, r, inputs):
        """Concise, structured-field summaries only; no free-form model reasoning."""
        if step == 'route':
            return (f"route={r['route']}; follow_up={r.get('is_follow_up', False)}; "
                    f"complexity={r.get('complexity', 'simple')}. {r.get('summary', '')}").strip()
        if step == 'followup':
            return ('Reference could not be resolved.' if r.get('needs_clarification')
                    else 'Standalone question: ' + r['standalone_question'])
        if step == 'plan':
            return (f"{r['complexity']}; {len(r['subquestions'])} subquestion(s); "
                    f"{len(r['retrieval_plan'])} planned search(es).")
        if step == 'retrieve':
            return f"mode={inputs['retrieval_mode']}; {len(r['evidence'])} chunk(s) for: {inputs['query'][:80]}"
        if step == 'rerank':
            return f"{len(r['evidence'])} of {len(inputs['evidence'])} candidate chunk(s) kept."
        if step == 'grade':
            return (f"sufficient={r['sufficient']}; accepted {len(r['accepted_evidence'])} chunk(s); "
                    f"{len(r['missing_subquestions'])} uncovered.")
        if step == 'retry_rewrite':
            return f"{len(r['queries'])} new query(ies); {len(r.get('dropped', []))} repeated query(ies) dropped."
        if step == 'generate':
            return (f"answer of {len(r['answer'])} characters; {len(r['citations'])} citation(s); "
                    f"grounded={r['grounded']}.")
        if step == 'verify':
            return f"verdict={r['verdict']}. {r.get('reason', '')}".strip()
        return step

    def _insufficient_message(self, state, code):
        if code == 'empty_knowledge_base':
            return 'The knowledge base contains no indexed documents, so a document-based answer is not possible.'
        missing = []
        if state.need_more:
            missing = state.need_more['missing_information']
        text = 'The available documents do not contain enough information to answer this question reliably.'
        missing = [m for m in dict.fromkeys(missing) if m.strip()]
        if missing:
            text += ' Missing: ' + '; '.join(missing[:5]) + '.'
        return text

    def _finish(self, state, status, code, message, agent=None):
        answered = status == 'answered'
        answer = state.answer if answered else None
        citations = answer['citations'] if answer else []
        by_id = {c['chunk_id']: c for c in state.accepted}
        counters = {'steps': state.steps, 'agent_calls': sum(state.agent_calls.values()),
                    'calls_by_agent': dict(state.agent_calls), 'technical_retries': state.retries,
                    'retrieval_rounds': state.rounds, 'retrieval_queries': len(state.retrieval_attempts),
                    'revisions': state.revisions}
        state.final = _plain({
            'status': status, 'code': code, 'message': message, 'session_id': state.session_id,
            'route': state.route, 'route_summary': state.route_summary,
            'answer': answer['text'] if answer else None,
            'grounded': answer['grounded'] if answer else False,
            'citations': citations, 'claims': answer.get('claims', []) if answer else [],
            'sources': [copy.deepcopy(by_id[c]) for c in citations if c in by_id],
            'verification': state.verification if answered else None,
            'question_used': state.search_question, 'subquestions': state.subquestions,
            'retrieval_plan': state.retrieval_plan, 'retrieval_attempts': state.retrieval_attempts,
            'partial_evidence': [] if answered else list(state.accepted_pool.values()),
            'missing_information': state.need_more['missing_information'] if state.need_more and not answered else [],
            'failed_agent': agent, 'events': state.events, 'decisions': state.decisions,
            'errors': state.errors, 'counters': counters,
            'duration_ms': round((self._clock() - state.started) * 1000, 3)})
        return state.final


def build_supervisor(kb, llm, generator, verifier, reranker=None, config=None):
    """Wire the standard agents. `llm(prompt) -> str` is the team's shared LLM adapter;
    `generator`/`verifier` are the Task 4 agents."""
    from kbai.retrieval.grader import Grader
    from kbai.agents.planner import Planner
    from kbai.agents.query_rewriter import QueryRewriter
    from kbai.retrieval.reranker import Reranker
    from kbai.retrieval.retriever import Retriever
    from kbai.agents.router import Router
    from kbai.orchestration.tool_registry import build_retrieval_registry
    agents = {'router': Router(llm), 'planner': Planner(llm), 'rewriter': QueryRewriter(llm),
              'reranker': reranker or Reranker(), 'grader': Grader(llm),
              'generator': generator, 'verifier': verifier}
    return Supervisor(agents, build_retrieval_registry(Retriever(kb), kb), kb=kb, config=config)
