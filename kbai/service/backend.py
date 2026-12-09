"""AppBackend: the single, documented entry point for the GUI (Task 5).

It owns the KnowledgeBase, conversation memory, the shared LLM, the Supervisor and the
settings, and exposes plain-data methods so screens never touch internals.
All validation errors are raised as ValueError with a message that can be shown to the user.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

from kbai.agents.generator import Generator
from kbai.kb import KnowledgeBase, DuplicateDocumentError, create_embedder
from kbai.kb.chunking import validate_chunk_params
from kbai.llm.llm_backend import LLMClient, create_llm
from kbai.service.memory import ConversationMemory
from kbai.retrieval.reranker import Reranker
from kbai.orchestration.shared_state import RETRIEVAL_MODES, OrchestratorConfig
from kbai.orchestration.supervisor import build_supervisor
from kbai.agents.verifier import Verifier

RETRIEVAL_SETTINGS = ('retrieval_mode', 'top_k', 'rerank_top_n', 'context_budget')
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _is_int(value):
    return type(value) is int


class AppBackend:
    def __init__(self, data_dir='data', llm=None, embedder=None, reranker=None):
        """llm: callable(prompt)->str (wrapped in LLMClient for usage counting); default from KB_LLM.
        embedder: embedder object or name ('hash' for offline tests); default pretrained MiniLM."""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        embedder = create_embedder(embedder) if isinstance(embedder, str) or embedder is None else embedder
        self.kb = KnowledgeBase(self.data_dir / 'kb', embedder=embedder)
        self.memory = ConversationMemory(self.data_dir / 'sessions.json')
        self.llm = llm if isinstance(llm, LLMClient) else (LLMClient(llm) if callable(llm) else create_llm())
        self.reranker = reranker or Reranker()
        self._settings_path = self.data_dir / 'app_settings.json'
        self.config = self._load_config()
        self._supervisor = None

    # ------------------------------------------------------------ construction helpers
    def _load_config(self):
        try:
            saved = json.loads(self._settings_path.read_text(encoding='utf-8'))
            return OrchestratorConfig().with_overrides({k: v for k, v in saved.items() if k in RETRIEVAL_SETTINGS})
        except (OSError, ValueError):
            return OrchestratorConfig()

    @property
    def supervisor(self):
        if self._supervisor is None:
            self._supervisor = build_supervisor(self.kb, self.llm, Generator(self.llm), Verifier(self.llm),
                                                reranker=self.reranker, config=self.config)
        return self._supervisor

    # ------------------------------------------------------------ Knowledge Base screen
    def documents(self):
        with self._lock:
            return [{'doc_id': d.doc_id, 'name': d.name, 'type': d.file_type, 'status': d.status,
                     'pages': d.num_pages, 'chunks': d.num_chunks, 'size_bytes': d.size_bytes,
                     'error': d.error, 'added_at': d.added_at} for d in self.kb.list_documents()]

    def kb_stats(self):
        with self._lock:
            return dict(self.kb.stats())

    def add_files(self, files):
        """files: iterable of (filename, bytes). Returns one outcome per file:
        {'name', 'ok', 'message', 'doc_id'}; invalid, empty, duplicate or oversized files never raise."""
        outcomes = []
        for name, data in files:
            outcome = {'name': name, 'ok': False, 'message': '', 'doc_id': None}
            try:
                if not isinstance(data, (bytes, bytearray)) or not data:
                    outcome['message'] = 'The file is empty.'
                elif len(data) > MAX_UPLOAD_BYTES:
                    outcome['message'] = f'The file is larger than {MAX_UPLOAD_BYTES // 2**20} MB.'
                else:
                    with self._lock:
                        record = self.kb.add_document(name, bytes(data))
                    outcome['doc_id'] = record.doc_id
                    if record.status == 'indexed':
                        outcome.update(ok=True, message=f'Indexed {record.num_chunks} chunk(s) from {record.num_pages} page(s).')
                    else:
                        outcome['message'] = record.error or 'The file could not be indexed.'
            except DuplicateDocumentError as exc:
                outcome['message'] = str(exc)
            except Exception as exc:
                outcome['message'] = f'Unexpected error: {exc}'
            outcomes.append(outcome)
        return outcomes

    def remove_document(self, doc_id):
        with self._lock:
            return self.kb.remove_document(doc_id)

    def rebuild_index(self, progress=None):
        with self._lock:
            return self.kb.rebuild_index(progress)

    def document_chunks(self, doc_id):
        with self._lock:
            return self.kb.get_chunks(doc_id)

    # ------------------------------------------------------------ Retrieval Settings screen
    def get_settings(self):
        with self._lock:
            return {'retrieval_mode': self.config.retrieval_mode, 'top_k': self.config.top_k,
                    'rerank_top_n': self.config.rerank_top_n, 'context_budget': self.config.context_budget,
                    'chunk_size': self.kb.chunk_size, 'chunk_overlap': self.kb.chunk_overlap}

    def update_settings(self, **changes):
        """Validate, apply and persist settings. Changing chunk size/overlap rebuilds the index.
        Returns {'saved': [...names], 'rebuilt': bool}. Raises ValueError (nothing is applied) if invalid."""
        allowed = set(RETRIEVAL_SETTINGS) | {'chunk_size', 'chunk_overlap'}
        unknown = sorted(set(changes) - allowed)
        if unknown:
            raise ValueError(f'Unknown setting: {unknown[0]}.')
        for name, value in changes.items():
            if name == 'retrieval_mode':
                if value not in RETRIEVAL_MODES:
                    raise ValueError(f'Retrieval mode must be one of {", ".join(RETRIEVAL_MODES)}.')
            elif not _is_int(value):
                raise ValueError(f'{name.replace("_", " ").capitalize()} must be a whole number.')
        with self._lock:
            retrieval = {k: v for k, v in changes.items() if k in RETRIEVAL_SETTINGS}
            new_config = self.config.with_overrides(retrieval) if retrieval else self.config   # validates ranges
            size = changes.get('chunk_size', self.kb.chunk_size)
            overlap = changes.get('chunk_overlap', self.kb.chunk_overlap)
            validate_chunk_params(size, overlap)
            rebuilt = (size, overlap) != (self.kb.chunk_size, self.kb.chunk_overlap)
            if rebuilt:
                self.kb.update_chunking(size, overlap, rebuild=True)
            self.config, self._supervisor = new_config, None
            tmp = self._settings_path.with_suffix('.tmp')
            tmp.write_text(json.dumps({k: getattr(new_config, k) for k in RETRIEVAL_SETTINGS}), encoding='utf-8')
            os.replace(tmp, self._settings_path)
            return {'saved': sorted(changes), 'rebuilt': rebuilt}

    # ------------------------------------------------------------ Chat / Sources / Agent Activity screens
    def new_session(self):
        return self.memory.new_session()

    def sessions(self):
        return self.memory.list_sessions()

    def messages(self, session_id):
        return self.memory.messages(session_id)

    def clear_history(self, session_id):
        self.memory.clear(session_id)

    def chat(self, session_id, question, on_event=None):
        """Answer one question inside a session and record both turns. Returns the Supervisor result
        plus 'rebuilt_index' (bool). Never raises for model/index problems; they are reported in
        result['status'] ('failed', 'insufficient_evidence', ...)."""
        if not self.memory.has_session(session_id):
            raise KeyError(f'Unknown session: {session_id}')
        with self._lock:
            history = self.memory.history(session_id)
            rebuilt = False
            if self.kb.stats()['needs_rebuild']:             # never search a stale index
                self.kb.rebuild_index()
                rebuilt = True
            self.llm.reset_usage()
            started = time.time()
            result = self.supervisor.run(question, session_id=session_id, history=history, on_event=on_event)
            result['usage'] = self.llm.usage()
            result['rebuilt_index'] = rebuilt
            result['finished_at'] = time.time()
            result['started_at'] = started
            if result['code'] not in ('empty_question', 'question_too_long', 'invalid_request'):
                self.memory.append(session_id, 'user', question.strip())
                self.memory.append(session_id, 'assistant', result['message'] or '(no message)',
                                   meta={k: result[k] for k in (
                                       'status', 'code', 'route', 'route_summary', 'grounded', 'citations',
                                       'claims', 'sources', 'events', 'decisions', 'errors', 'counters',
                                       'retrieval_attempts', 'subquestions', 'question_used', 'verification',
                                       'missing_information', 'usage', 'duration_ms')})
            return result

    # ------------------------------------------------------------ Evaluation screen
    def evaluation_context(self):
        """Objects the evaluation needs: same KB, LLM, reranker and settings for all three systems."""
        return {'kb': self.kb, 'llm': self.llm, 'reranker': self.reranker, 'config': self.config,
                'supervisor': self.supervisor, 'settings': self.settings_snapshot()}

    def settings_snapshot(self):
        return {**asdict(self.config), 'chunk_size': self.kb.chunk_size, 'chunk_overlap': self.kb.chunk_overlap,
                'embedding_model': self.kb.embedder.model_name, 'reranker': self.reranker.model_name,
                'llm': getattr(self.llm, 'name', 'llm')}
