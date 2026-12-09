"""Custom registry of callable tools with parameter validation.

registry.call(name, params) always returns a structured dict:
    {'status': 'ok',    'tool': name, 'result': value, 'error': None}
    {'status': 'error', 'tool': name, 'result': None,
     'error': {'code': ..., 'message': ..., 'field': ... or None}}
Error codes: unknown_tool, invalid_params, tool_error (the tool reported
status='error'), tool_failed (the tool raised an exception).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

_TYPES = ('string', 'integer', 'number', 'boolean', 'array')
_NAME = re.compile(r'^[a-z][a-z0-9_]*$')


@dataclass(frozen=True)
class Param:
    type: str                       # string | integer | number | boolean | array
    required: bool = True
    default: object = None
    min: float | None = None
    max: float | None = None
    choices: tuple | None = None
    nonempty: bool = False          # strings/arrays: must not be blank/empty
    description: str = ''

    def __post_init__(self):
        if self.type not in _TYPES:
            raise ValueError(f'Unknown parameter type: {self.type}')

    def to_dict(self):
        out = {'type': self.type, 'required': self.required, 'description': self.description}
        for key in ('default', 'min', 'max'):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if self.choices:
            out['choices'] = list(self.choices)
        return out


class _ParamError(Exception):
    def __init__(self, message, field):
        super().__init__(message)
        self.field = field


def _check(name, spec, value):
    kind = spec.type
    if kind == 'string':
        if not isinstance(value, str):
            raise _ParamError(f'{name} must be a string.', name)
        if spec.nonempty and not value.strip():
            raise _ParamError(f'{name} must not be empty.', name)
    elif kind == 'integer':
        if type(value) is not int:          # bool is not an integer parameter
            raise _ParamError(f'{name} must be an integer.', name)
    elif kind == 'number':
        if type(value) not in (int, float) or not math.isfinite(value):
            raise _ParamError(f'{name} must be a finite number.', name)
    elif kind == 'boolean':
        if type(value) is not bool:
            raise _ParamError(f'{name} must be a boolean.', name)
    elif kind == 'array':
        if not isinstance(value, list):
            raise _ParamError(f'{name} must be a list.', name)
        if spec.nonempty and not value:
            raise _ParamError(f'{name} must not be empty.', name)
    if kind in ('integer', 'number'):
        if spec.min is not None and value < spec.min:
            raise _ParamError(f'{name} must be at least {spec.min}.', name)
        if spec.max is not None and value > spec.max:
            raise _ParamError(f'{name} must be at most {spec.max}.', name)
    if spec.choices is not None and value not in spec.choices:
        raise _ParamError(f'{name} must be one of {list(spec.choices)}.', name)
    return value


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, name, func, params=None, description=''):
        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError('Tool name must be lowercase letters, digits and underscores.')
        if name in self._tools:
            raise ValueError(f'Tool already registered: {name}')
        if not callable(func):
            raise TypeError('Tool must be callable.')
        params = dict(params or {})
        if any(not isinstance(p, Param) for p in params.values()):
            raise TypeError('Tool parameters must be Param instances.')
        self._tools[name] = (func, params, description)

    def has(self, name):
        return name in self._tools

    def names(self):
        return sorted(self._tools)

    def describe(self):
        """JSON-serializable tool schemas (for prompts, documentation or the GUI)."""
        return [{'name': n, 'description': d, 'params': {k: p.to_dict() for k, p in ps.items()}}
                for n, (_, ps, d) in sorted(self._tools.items())]

    @staticmethod
    def _error(name, code, message, field=None):
        return {'status': 'error', 'tool': name, 'result': None,
                'error': {'code': code, 'message': message, 'field': field}}

    def validate(self, name, params):
        """Return validated parameters with defaults applied; raise _ParamError."""
        _, specs, _ = self._tools[name]
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise _ParamError('Parameters must be a dict.', None)
        unknown = sorted(set(params) - set(specs))
        if unknown:
            raise _ParamError(f'Unknown parameter: {unknown[0]}.', unknown[0])
        clean = {}
        for key, spec in specs.items():
            if key not in params or params[key] is None:
                if spec.required:
                    raise _ParamError(f'Missing required parameter: {key}.', key)
                if spec.default is not None:
                    clean[key] = spec.default
                continue
            clean[key] = _check(key, spec, params[key])
        return clean

    def call(self, name, params=None):
        if name not in self._tools:
            return self._error(str(name), 'unknown_tool', f'Unknown tool: {name}')
        try:
            clean = self.validate(name, params)
        except _ParamError as exc:
            return self._error(name, 'invalid_params', str(exc), exc.field)
        try:
            result = self._tools[name][0](**clean)
        except Exception as exc:
            return self._error(name, 'tool_failed', str(exc) or type(exc).__name__)
        if isinstance(result, dict) and result.get('status') == 'error':
            return self._error(name, 'tool_error', str(result.get('error') or 'Tool reported an error.'))
        return {'status': 'ok', 'tool': name, 'result': result, 'error': None}


def build_retrieval_registry(retriever, kb=None):
    """Registry with the `retrieve` tool (wraps the Retriever agent) and, if a
    KnowledgeBase is supplied, `get_chunk` for citation lookups."""
    registry = ToolRegistry()

    def retrieve(query, retrieval_mode='hybrid', top_k=5):
        return retriever.run({'query': query, 'retrieval_mode': retrieval_mode, 'top_k': top_k})

    registry.register('retrieve', retrieve, {
        'query': Param('string', nonempty=True, description='Search query.'),
        'retrieval_mode': Param('string', required=False, default='hybrid',
                                choices=('semantic', 'keyword', 'hybrid')),
        'top_k': Param('integer', required=False, default=5, min=1, max=100),
    }, 'Search the knowledge base and return ranked evidence chunks.')
    if kb is not None:
        def get_chunk(chunk_id):
            chunk = kb.get_chunk(chunk_id)
            if chunk is None:
                return {'status': 'error', 'error': f'Unknown chunk ID: {chunk_id}'}
            return chunk

        registry.register('get_chunk', get_chunk, {
            'chunk_id': Param('string', nonempty=True)}, 'Look up one indexed chunk by ID.')
    return registry
