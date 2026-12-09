"""Conversation memory: isolated chat sessions with optional JSON persistence.

Each session has its own message list; nothing is shared between sessions. Assistant messages
may carry `meta` (status, sources, events, ...) so cited excerpts stay available even if a
document is later deleted or the index is rebuilt.
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time
import uuid
from pathlib import Path

ROLES = ('user', 'assistant')


class ConversationMemory:
    def __init__(self, path=None):
        """path: optional JSON file; sessions are saved after every change and reloaded on start."""
        self._lock = threading.RLock()
        self._sessions = {}
        self.path = Path(path) if path else None
        if self.path and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding='utf-8'))
                if isinstance(data, dict):
                    self._sessions = {k: v for k, v in data.items()
                                      if isinstance(v, dict) and isinstance(v.get('messages'), list)}
            except (OSError, json.JSONDecodeError):
                self._sessions = {}          # unreadable file: start empty rather than crash

    # ------------------------------------------------------------ sessions
    def new_session(self, title=None):
        with self._lock:
            session_id = 's-' + uuid.uuid4().hex[:10]
            self._sessions[session_id] = {'title': title or 'New conversation',
                                          'created_at': time.time(), 'messages': []}
            self._save()
            return session_id

    def has_session(self, session_id):
        return session_id in self._sessions

    def list_sessions(self):
        with self._lock:
            return [{'session_id': k, 'title': v['title'], 'created_at': v['created_at'],
                     'messages': len(v['messages'])}
                    for k, v in sorted(self._sessions.items(), key=lambda kv: -kv[1]['created_at'])]

    def delete_session(self, session_id):
        with self._lock:
            self._require(session_id)
            del self._sessions[session_id]
            self._save()

    # ------------------------------------------------------------ messages
    def append(self, session_id, role, content, meta=None):
        if role not in ROLES:
            raise ValueError('role must be user or assistant.')
        if not isinstance(content, str) or not content.strip():
            raise ValueError('content must be a nonempty string.')
        with self._lock:
            session = self._require(session_id)
            session['messages'].append({'role': role, 'content': content.strip(), 'time': time.time(),
                                        'meta': copy.deepcopy(meta) if meta else {}})
            if role == 'user' and session['title'] == 'New conversation':
                session['title'] = content.strip()[:50]
            self._save()

    def messages(self, session_id):
        """Full messages including meta (deep copies)."""
        with self._lock:
            return copy.deepcopy(self._require(session_id)['messages'])

    def history(self, session_id, max_messages=8):
        """Plain [{'role', 'content'}] for the Supervisor: the most recent messages only."""
        with self._lock:
            messages = self._require(session_id)['messages'][-max_messages:]
            return [{'role': m['role'], 'content': m['content']} for m in messages]

    def clear(self, session_id):
        """Clear history of one session (the session stays)."""
        with self._lock:
            session = self._require(session_id)
            session['messages'] = []
            session['title'] = 'New conversation'
            self._save()

    # ------------------------------------------------------------ internals
    def _require(self, session_id):
        if session_id not in self._sessions:
            raise KeyError(f'Unknown session: {session_id}')
        return self._sessions[session_id]

    def _save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + '.tmp')
        tmp.write_text(json.dumps(self._sessions, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, self.path)
