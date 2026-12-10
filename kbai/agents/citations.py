"""Citation helpers shared by the Generator, Verifier and the GUI.

Prompts show the model short aliases (S1, S2, ...) instead of long chunk IDs, because
small models copy long IDs unreliably. The Generator maps aliases back to real chunk IDs
and rewrites the answer so that its markers are [1], [2], ... = position in `citations`.
Unknown aliases are dropped, so a document ID is never invented.
"""
from __future__ import annotations

import re

_GROUP = re.compile(r'\[\s*S\d+(?:\s*[,;/]\s*S\d+)*\s*\]', re.IGNORECASE)
_ALIAS = re.compile(r'S(\d+)', re.IGNORECASE)
_NUMBERED = re.compile(r'\[(\d{1,3})\]')
_LATE_MARKERS = re.compile(r'([.!?])[ \t]*\n?[ \t]*((?:\[\d{1,3}\][ \t]*)+)')
_SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9\[(؀-ۿ])')
_NUMBER = re.compile(r'\d[\d,]*(?:\.\d+)?')


def evidence_aliases(evidence):
    """[('S1', chunk), ('S2', chunk), ...] in the given order."""
    return [(f'S{i}', chunk) for i, chunk in enumerate(evidence, 1)]


def source_label(chunk):
    """Human-readable source: 'doc name, p.3' (page omitted when unknown)."""
    name = chunk.get('doc_name') or chunk.get('doc_id') or 'unknown source'
    page = chunk.get('page')
    return f'{name}, p.{page}' if page else name


def rewrite_citations(raw, alias_to_chunk_id):
    """Replace [S1] / [S1, S2] markers by [n] markers.

    Returns (text, citations, unknown): `citations` lists chunk IDs in order of first use
    (marker [n] refers to citations[n-1]); `unknown` lists aliases the model invented.
    """
    citations, unknown = [], []

    def number(chunk_id):
        if chunk_id not in citations:
            citations.append(chunk_id)
        return citations.index(chunk_id) + 1

    def replace(match):
        numbers = []
        for alias in _ALIAS.findall(match.group(0)):
            chunk_id = alias_to_chunk_id.get('S' + alias)
            if chunk_id is None:
                unknown.append('S' + alias)
            else:
                numbers.append(number(chunk_id))
        return ''.join(f'[{n}]' for n in dict.fromkeys(numbers))

    text = _GROUP.sub(replace, raw)
    text = re.sub(r'\s+([.,;:!?])', r'\1', re.sub(r'[ \t]{2,}', ' ', text)).strip()
    return text, citations, unknown


def strip_markers(text):
    """Remove every citation marker (used for general-knowledge answers)."""
    text = _GROUP.sub('', text)
    text = _NUMBERED.sub('', text)
    return re.sub(r'\s+([.,;:!?])', r'\1', re.sub(r'[ \t]{2,}', ' ', text)).strip()


def split_claims(answer, citations):
    """Split an answer into sentences with the chunk IDs each one cites.

    Returns [{'text': sentence without markers, 'chunk_ids': [...], 'markers': [n, ...]}].
    A marker number outside `citations` is reported in 'markers' but maps to no chunk.
    A marker written after the full stop ("... 21 days. [1]") is moved in front of it first, so it stays with
    its own sentence instead of becoming an uncited claim plus an empty one.
    """
    claims = []
    answer = _LATE_MARKERS.sub(lambda m: ''.join(re.findall(r'\[\d{1,3}\]', m.group(2))) + m.group(1) + ' ', answer.strip()).strip()
    for sentence in _SENTENCE.split(answer):
        if not sentence.strip():
            continue
        numbers = [int(n) for n in _NUMBERED.findall(sentence)]
        ids = [citations[n - 1] for n in numbers if 1 <= n <= len(citations)]
        claims.append({'text': strip_markers(sentence), 'chunk_ids': list(dict.fromkeys(ids)),
                       'markers': numbers})
    return claims


def numbers_in(text):
    """Numeric tokens with thousands separators removed ('3,500' -> '3500')."""
    return {n.replace(',', '').rstrip('.') for n in _NUMBER.findall(text)}
