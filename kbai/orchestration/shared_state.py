"""Shared state schema and orchestration settings.

SharedState is owned exclusively by the Supervisor. Agents never receive it:
they receive a deep-copied dict containing only the keys they need (their
documented contract) and return a new result dict.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

RETRIEVAL_MODES = ('semantic', 'keyword', 'hybrid')


@dataclass(frozen=True)
class OrchestratorConfig:
    retrieval_mode: str = 'hybrid'
    top_k: int = 5                      # chunks per search
    rerank_top_n: int = 5               # chunks kept after reranking
    context_budget: int = 6000          # characters of evidence text
    max_retrieval_rounds: int = 3       # first search + at most 2 retries
    max_agent_retries: int = 1          # technical retries per failing step
    max_revisions: int = 2              # Generator revisions requested by the Verifier
    max_steps: int = 60                 # absolute guard against any loop
    max_subquestions: int = 4
    max_rewrite_queries: int = 3

    def __post_init__(self):
        if self.retrieval_mode not in RETRIEVAL_MODES:
            raise ValueError(f'retrieval_mode must be one of {list(RETRIEVAL_MODES)}.')
        bounds = {'top_k': (1, 100), 'rerank_top_n': (1, 100), 'context_budget': (1, 1_000_000),
                  'max_retrieval_rounds': (1, 10), 'max_agent_retries': (0, 5),
                  'max_revisions': (0, 5), 'max_steps': (5, 500),
                  'max_subquestions': (2, 8), 'max_rewrite_queries': (1, 6)}
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{name} must be an integer from {low} to {high}.')

    def with_overrides(self, overrides):
        """Return a validated copy; unknown setting names are rejected."""
        if not overrides:
            return self
        if not isinstance(overrides, dict):
            raise ValueError('settings must be a dict.')
        unknown = sorted(set(overrides) - {f.name for f in fields(self)})
        if unknown:
            raise ValueError(f'Unknown setting: {unknown[0]}.')
        return replace(self, **overrides)


@dataclass
class SharedState:
    # --- request and session context
    question: str
    session_id: str | None = None
    history: list = field(default_factory=list)
    kb_overview: dict | None = None
    config: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    # --- routing
    route: str | None = None            # general | knowledge | clarify
    route_summary: str = ''
    is_follow_up: bool = False
    complexity_hint: str = 'simple'
    clarification_question: str = ''
    standalone_question: str | None = None
    followup_resolved: bool = False
    rerouted: bool = False
    # --- plan
    plan_done: bool = False
    complexity: str = 'simple'
    subquestions: list = field(default_factory=list)
    retrieval_plan: list = field(default_factory=list)
    pending: list = field(default_factory=list)          # searches not yet executed
    # --- retrieval and evidence
    retrieval_attempts: list = field(default_factory=list)
    tried: set = field(default_factory=set)              # {(normalized query, mode)}
    tried_queries: list = field(default_factory=list)    # [{'query', 'mode'}] in order
    rounds: int = 0
    candidates: dict = field(default_factory=dict)       # chunk_id -> chunk (kept across retries)
    ranked: list = field(default_factory=list)
    grading_evidence: list = field(default_factory=list)
    accepted_pool: dict = field(default_factory=dict)    # chunk_id -> chunk accepted so far
    needs_rerank: bool = False
    needs_grade: bool = False
    grade: dict | None = None
    accepted: list = field(default_factory=list)
    need_more: dict | None = None        # {'source', 'missing_subquestions', 'missing_information'}
    search_exhausted: bool = False
    # --- answer
    answer: dict | None = None           # {'text', 'citations', 'grounded'}
    verification: dict | None = None     # {'verdict', 'reason', 'source'}
    feedback: str | None = None
    revisions: int = 0
    # --- control and logs
    steps: int = 0
    failures: dict = field(default_factory=dict)         # consecutive failures per step
    retries: int = 0
    agent_calls: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    started: float = 0.0
    listener: object = None
    final: dict | None = None

    @property
    def search_question(self):
        """The question every search and grading step uses (follow-ups resolved)."""
        return self.standalone_question or self.question
