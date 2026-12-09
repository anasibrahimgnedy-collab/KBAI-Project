"""Strict validation of JSON produced by an LLM.

Model output is never application state until it has passed these helpers.
Surrounding prose is rejected; a single Markdown JSON fence is tolerated, as in
the Grader. Failures raise LLMOutputError so the calling agent returns
status='error' instead of passing unvalidated data onward.
"""
import json


class LLMOutputError(ValueError):
    """The model response did not satisfy the expected structure."""


def parse_json_object(raw):
    if not isinstance(raw, str):
        raise LLMOutputError('LLM must return a JSON string.')
    text = raw.strip()
    if text.startswith('```json\n') and text.endswith('```'):
        text = text[8:-3].strip()
    elif text.startswith('```\n') and text.endswith('```'):
        text = text[4:-3].strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f'LLM output is not valid JSON: {exc.msg}.') from None
    if not isinstance(data, dict):
        raise LLMOutputError('LLM output must be a JSON object.')
    return data


def get_str(data, key, *, required=True, allow_empty=False, max_len=None, truncate=False, default=''):
    """Return a stripped string field. `truncate` clips display-only text."""
    if key not in data or data[key] is None:
        if required:
            raise LLMOutputError(f'Missing field: {key}.')
        return default
    value = data[key]
    if not isinstance(value, str):
        raise LLMOutputError(f'Field {key} must be a string.')
    value = value.strip()
    if not value and not allow_empty:
        if required:
            raise LLMOutputError(f'Field {key} must not be empty.')
        return default
    if max_len is not None and len(value) > max_len:
        if not truncate:
            raise LLMOutputError(f'Field {key} is longer than {max_len} characters.')
        value = value[:max_len].rstrip()
    return value


def get_bool(data, key, *, default=None):
    """Strict boolean: the strings "true"/"false" are rejected."""
    if key not in data or data[key] is None:
        if default is None:
            raise LLMOutputError(f'Missing field: {key}.')
        return default
    if type(data[key]) is not bool:
        raise LLMOutputError(f'Field {key} must be a boolean.')
    return data[key]


def get_enum(data, key, choices, *, default=None):
    if key not in data or data[key] is None:
        if default is None:
            raise LLMOutputError(f'Missing field: {key}.')
        return default
    value = data[key]
    if not isinstance(value, str) or value.strip().casefold() not in choices:
        raise LLMOutputError(f'Field {key} must be one of {list(choices)}.')
    return value.strip().casefold()


def get_list(data, key, *, required=True):
    if key not in data or data[key] is None:
        if required:
            raise LLMOutputError(f'Missing field: {key}.')
        return []
    if not isinstance(data[key], list):
        raise LLMOutputError(f'Field {key} must be a list.')
    return data[key]
