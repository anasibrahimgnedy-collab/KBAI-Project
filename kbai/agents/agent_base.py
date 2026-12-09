"""Common agent interface and input helpers for the orchestration agents.

Contract shared with Task 2's Retriever/Reranker/Grader:
    agent.run(state: dict) -> dict   with  'status' in {'ok', 'error'}  and  'error'
The agent never mutates `state`; it returns a new result. Technical failures and
invalid model output become status='error' results, never exceptions.
"""
import json
import re

from kbai.llm.llm_json import LLMOutputError, parse_json_object

MAX_QUERY_CHARS = 2000
MAX_HISTORY_MESSAGES = 8
MAX_HISTORY_CHARS = 600
MAX_OVERVIEW_NAMES = 30


class BaseAgent:
    """Subclasses implement execute(state) -> dict of result fields."""
    name = 'agent'

    def execute(self, state):
        raise NotImplementedError

    def error_fields(self):
        """Default result fields returned together with an error."""
        return {}

    def run(self, state):
        try:
            if not isinstance(state, dict):
                raise ValueError('State must be a dict.')
            fields = self.execute(state)
        except Exception as exc:
            return {**self.error_fields(), 'status': 'error',
                    'error': str(exc) or type(exc).__name__}
        return {'status': 'ok', **fields, 'error': None}


class LLMAgent(BaseAgent):
    def __init__(self, llm):
        """llm(prompt: str) -> str; use the team's shared LLM backend."""
        if not callable(llm):
            raise TypeError('llm must be callable.')
        self.llm = llm

    repair_attempts = 1

    def ask_json(self, prompt):
        """Ask the model for one JSON object (syntax checked only)."""
        return self.ask_checked(prompt, lambda data: data)

    def ask_checked(self, prompt, parse):
        """Ask the model, then run `parse(data)` (the agent's strict validation) on the JSON object it returned.

        Small models sometimes emit near-valid JSON (a stray quote) or valid JSON that breaks a schema rule
        (e.g. "covered" with no evidence). Decoding is deterministic, so an identical retry would fail
        identically. Instead the model gets ONE chance to correct itself: the prompt is repeated with the validation
        error and its rejected reply. Anything still invalid raises - there is no silent repair and no default value.
        `parse` must be free of side effects on outer state, because it can run twice."""
        raw = self.llm(prompt)
        for attempt in range(self.repair_attempts + 1):
            try:
                return parse(parse_json_object(raw))
            except ValueError as exc:                          # LLMOutputError is a ValueError
                if attempt == self.repair_attempts or not isinstance(raw, str):
                    raise
                raw = self.llm(prompt + '\n\nYour previous reply was rejected: ' + str(exc)
                               + '\nPrevious reply:\n' + raw.strip()[:800]
                               + '\nReply again with ONLY one valid JSON object that fixes this and nothing else.')


def require_text(state, key='query', max_chars=MAX_QUERY_CHARS):
    value = state.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{key} must be a nonempty string.')
    value = value.strip()
    if len(value) > max_chars:
        raise ValueError(f'{key} is longer than {max_chars} characters.')
    return value


def clean_history(history):
    """Validate chat history; keep only the most recent messages, clipped."""
    if history is None:
        return []
    if not isinstance(history, list):
        raise ValueError('history must be a list of {"role", "content"} messages.')
    cleaned = []
    for message in history:
        if (not isinstance(message, dict) or message.get('role') not in ('user', 'assistant')
                or not isinstance(message.get('content'), str)):
            raise ValueError('Each history message needs role user/assistant and string content.')
        content = message['content'].strip()
        if content:
            cleaned.append({'role': message['role'], 'content': content[:MAX_HISTORY_CHARS]})
    return cleaned[-MAX_HISTORY_MESSAGES:]


def clean_overview(overview):
    """Validate the optional knowledge-base overview {'documents': int, 'names': [str]}."""
    if overview is None:
        return None
    if (not isinstance(overview, dict) or type(overview.get('documents')) is not int
            or overview['documents'] < 0):
        raise ValueError('kb_overview must contain a nonnegative integer "documents".')
    names = overview.get('names', [])
    if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
        raise ValueError('kb_overview names must be a list of strings.')
    return {'documents': overview['documents'],
            'names': [n.strip()[:120] for n in names[:MAX_OVERVIEW_NAMES]]}


def normalize_query(text):
    """Key for 'identical query' checks: case, punctuation and spacing are ignored."""
    return ' '.join(re.findall(r'\w+', text.casefold()))


def data_block(payload):
    """Serialize untrusted input for a prompt so it cannot masquerade as instructions."""
    return json.dumps(payload, ensure_ascii=False)
