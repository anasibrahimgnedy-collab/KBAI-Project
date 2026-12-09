"""Generate the architecture and agent-workflow diagrams as SVG (no third-party packages).

    python docs/diagrams/make_diagrams.py        ->  docs/diagrams/architecture.svg, agent_workflow.svg
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
PALETTE = {'gui': '#dbeafe', 'backend': '#e0e7ff', 'agent': '#dcfce7', 'tool': '#fef9c3', 'store': '#f3f4f6',
           'llm': '#fce7f3', 'decision': '#fed7aa', 'end': '#e5e7eb', 'ok': '#bbf7d0', 'bad': '#fecaca'}


class Svg:
    def __init__(self, width, height, title):
        self.w, self.h, self.parts = width, height, []
        self.title = title

    def box(self, x, y, w, h, text, kind='agent', size=13, bold=False, sub=None, shape='rect'):
        fill = PALETTE[kind]
        if shape == 'diamond':
            pts = f'{x + w / 2},{y} {x + w},{y + h / 2} {x + w / 2},{y + h} {x},{y + h / 2}'
            self.parts.append(f'<polygon points="{pts}" fill="{fill}" stroke="#374151" stroke-width="1.3"/>')
        else:
            rx = 18 if shape == 'pill' else 6
            self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="#374151" stroke-width="1.3"/>')
        lines = text.split('\n')
        sub_lines = sub.split('\n') if sub else []
        total = len(lines) + len(sub_lines)
        top = y + h / 2 - (total - 1) * (size + 2) / 2
        for i, line in enumerate(lines):
            weight = ' font-weight="700"' if bold else ''
            self.parts.append(f'<text x="{x + w / 2}" y="{top + i * (size + 2) + size / 3}" text-anchor="middle" '
                              f'font-size="{size}"{weight}>{escape(line)}</text>')
        for j, line in enumerate(sub_lines):
            self.parts.append(f'<text x="{x + w / 2}" y="{top + (len(lines) + j) * (size + 2) + size / 3}" text-anchor="middle" '
                              f'font-size="{size - 2}" fill="#4b5563">{escape(line)}</text>')

    def group(self, x, y, w, h, label):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="none" stroke="#6b7280" '
                          f'stroke-width="1.2" stroke-dasharray="6 4"/>')
        self.parts.append(f'<text x="{x + 10}" y="{y + 18}" font-size="13" font-weight="700" fill="#374151">{escape(label)}</text>')

    def arrow(self, points, label=None, dashed=False, label_at=0, dx=6, dy=-6, color='#374151'):
        path = ' '.join(f'{px},{py}' for px, py in points)
        dash = ' stroke-dasharray="5 4"' if dashed else ''
        self.parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="1.5"{dash} marker-end="url(#a)"/>')
        if label:
            (x1, y1), (x2, y2) = points[label_at], points[label_at + 1]
            self.parts.append(f'<text x="{(x1 + x2) / 2 + dx}" y="{(y1 + y2) / 2 + dy}" font-size="11" fill="{color}">{escape(label)}</text>')

    def text(self, x, y, text, size=12, anchor='start', color='#111827', bold=False):
        weight = ' font-weight="700"' if bold else ''
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}"{weight}>{escape(text)}</text>')

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
                f'font-family="Helvetica, Arial, sans-serif"><title>{escape(self.title)}</title>'
                '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
                '<path d="M0,0 L10,5 L0,10 z" fill="#374151"/></marker></defs>'
                f'<rect width="{self.w}" height="{self.h}" fill="white"/>')
        (OUT / name).write_text(head + ''.join(self.parts) + '</svg>', encoding='utf-8')


def architecture():
    s = Svg(1180, 700, 'System architecture')
    s.text(590, 28, 'Agentic RAG - system architecture', 18, 'middle', bold=True)
    s.group(20, 45, 1140, 100, 'Presentation: Streamlit GUI (app.py + gui_helpers.py)')
    for i, name in enumerate(['Knowledge Base', 'Chat', 'Sources', 'Agent Activity', 'Retrieval Settings', 'Evaluation']):
        s.box(35 + i * 187, 80, 170, 46, name, 'gui')
    s.box(20, 175, 1140, 54, 'AppBackend (backend.py)', 'backend', 15, True,
          'documents, validated settings, sessions, chat(), token usage, evaluation context')
    s.arrow([(590, 145), (590, 175)], 'AppBackend methods only', dx=8, dy=-2)
    # row 3
    s.group(20, 262, 620, 230, 'Orchestration (supervisor.py, shared_state.py, tool_registry.py)')
    s.box(35, 290, 590, 36, 'Supervisor: state machine, bounded retries, fallbacks, event log', 'backend', 13, True)
    for i, name in enumerate(['Router', 'Planner', 'Query\nRewriter', 'Reranker', 'Evidence\nGrader', 'Generator', 'Verifier']):
        s.box(35 + i * 85, 346, 77, 50, name, 'agent', 12)
    s.box(35, 420, 285, 56, 'Tool registry: validated params,\nstructured errors (retrieve, get_chunk)', 'tool', 12)
    s.box(340, 420, 285, 56, 'Retriever: keyword | semantic | hybrid (RRF)\nover the local index', 'tool', 12)
    s.arrow([(320, 448), (340, 448)])
    s.arrow([(330, 229), (330, 262)], 'run(question, history)', dx=8, dy=0)
    s.box(665, 330, 160, 110, 'KnowledgeBase (kb/)', 'backend', 13, True, 'ingest, chunk,\nembed, store')
    s.box(840, 330, 150, 110, 'Conversation\nMemory', 'backend', 13, True, 'sessions, messages,\nanswer metadata')
    s.box(1005, 330, 155, 110, 'Evaluation', 'backend', 13, True, 'Direct LLM\nTraditional RAG\nAgentic RAG')
    s.arrow([(745, 229), (745, 330)])
    s.arrow([(915, 229), (915, 330)])
    s.arrow([(1082, 229), (1082, 330)])
    s.arrow([(625, 448), (665, 420)], 'search', dx=-8, dy=22)
    s.box(20, 520, 1140, 54, 'LLMClient (llm_backend.py): one shared local model for every agent and for all three evaluated systems', 'llm', 13, True,
          'Qwen3 via transformers, greedy decoding, call and token counters')
    s.arrow([(330, 492), (330, 520)], 'prompts (untrusted text sent as data)', dx=8, dy=-2)
    s.arrow([(1082, 440), (1082, 520)])
    s.group(20, 600, 1140, 90, 'Local storage (nothing leaves the machine)')
    s.box(35, 625, 270, 52, 'KnowledgeBase: data/kb/\nraw/ pages/ documents.json settings.json', 'store', 12)
    s.box(320, 625, 270, 52, 'KnowledgeBase: data/kb/index/\nvectors.npy chunks.json index_meta.json', 'store', 12)
    s.box(605, 625, 270, 52, 'Memory + settings:\ndata/sessions.json, data/app_settings.json', 'store', 12)
    s.box(890, 625, 255, 52, 'Evaluation: eval_results/*.json|md\neval_data/ corpus + questions', 'store', 12)
    s.save('architecture.svg')


def workflow():
    s = Svg(1240, 900, 'Agent workflow')
    s.text(620, 26, 'Agentic RAG - agent workflow (Supervisor-controlled)', 18, 'middle', bold=True)
    s.box(530, 45, 180, 40, 'User question + history', 'end', 13, shape='pill')
    s.box(530, 110, 180, 44, 'Router', 'agent', 14, True)
    s.arrow([(620, 85), (620, 110)])
    # clarify (left) and general (right)
    s.box(40, 190, 190, 52, 'Ask the user\na clarifying question', 'end', 12, shape='pill')
    s.box(40, 270, 190, 36, 'Status: clarification_needed', 'ok', 11)
    s.arrow([(620, 154), (620, 172), (135, 172), (135, 190)], 'route = clarify', label_at=1, dx=-40, dy=-6)
    s.arrow([(135, 242), (135, 270)])
    s.box(1010, 190, 190, 52, 'General question:\nno documents needed', 'end', 12, shape='pill')
    s.arrow([(620, 154), (620, 172), (1105, 172), (1105, 190)], 'route = general', label_at=1, dx=-20, dy=-6)
    s.arrow([(1105, 242), (1105, 662), (720, 662)])
    s.arrow([(620, 172), (620, 200)], 'route = knowledge', dx=8, dy=4)
    # spine
    s.box(520, 200, 200, 44, 'Query Rewriter (follow-ups only)\nresolve references', 'agent', 12)
    s.box(520, 270, 200, 44, 'Planner\nsub-questions + searches', 'agent', 12)
    s.arrow([(620, 244), (620, 270)])
    s.box(520, 340, 200, 44, 'Retrieve (tool registry)\nkeyword / semantic / hybrid', 'tool', 12)
    s.arrow([(620, 314), (620, 340)])
    s.box(520, 410, 200, 40, 'Reranker (cross-encoder)', 'agent', 12)
    s.arrow([(620, 384), (620, 410)])
    s.box(520, 475, 200, 40, 'Evidence Grader', 'agent', 12)
    s.arrow([(620, 450), (620, 475)])
    s.box(535, 540, 170, 70, 'Evidence\nsufficient?', 'decision', 13, shape='diamond')
    s.arrow([(620, 515), (620, 540)])
    s.box(520, 640, 200, 44, 'Generator\ncited answer + claims', 'agent', 12)
    s.arrow([(620, 610), (620, 640)], 'yes', dx=6, dy=2)
    s.box(520, 725, 200, 44, 'Verifier\ndeterministic checks + LLM', 'agent', 12)
    s.arrow([(620, 684), (620, 725)])
    s.box(520, 815, 200, 40, 'Status: answered', 'ok', 12, shape='pill')
    s.arrow([(620, 769), (620, 815)], 'verdict = pass', dx=6, dy=0)
    # stop (right)
    s.box(850, 565, 220, 50, 'Status: insufficient_evidence\n(round limit or nothing left to try)', 'bad', 11)
    s.arrow([(705, 575), (850, 585)], 'no, limit reached', label_at=0, dx=-30, dy=-8)
    # revise (right)
    s.arrow([(720, 747), (800, 747), (800, 662)], 'revise (max 2)', label_at=0, dx=6, dy=-6)
    # retry loop (left)
    s.box(190, 440, 230, 56, 'Query Rewriter (retry):\nnew query / other retrieval mode', 'agent', 12)
    s.arrow([(535, 575), (305, 575), (305, 496)], 'no, rounds left', label_at=0, dx=-70, dy=-6)
    s.arrow([(305, 440), (305, 362), (520, 362)], 'search again (max 3 rounds)', label_at=1, dx=-95, dy=-6)
    s.arrow([(520, 747), (390, 747), (390, 496)], 'retrieve_more', label_at=0, dx=-60, dy=-6)
    s.text(20, 885, 'Generator (needs_more_evidence) or Verifier (retrieve_more) may also send the workflow back to the retry rewriter. '
                    'A failed agent is retried once, then a documented fallback applies or the run ends as "failed".', 11, color='#4b5563')
    s.save('agent_workflow.svg')


if __name__ == '__main__':
    architecture()
    workflow()
    print('written:', ', '.join(sorted(p.name for p in OUT.glob('*.svg'))))
