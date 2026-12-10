"""Print markdown tables comparing two saved evaluation runs (every number is read from the JSON files).

    python docs/compare_runs.py                                   # Qwen run 2 vs Claude Haiku 5.5
    python docs/compare_runs.py eval_results/latest.json eval_results/claude-haiku-5-5/latest.json

The tables in docs/EVALUATION.md section 5 and the second-model section of reports/Project_Report.pdf come from here
(docs/pdf/facts.py uses the same functions).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'pdf'))
from facts import ROOT, SYS_LABEL, SYSTEMS, comparison_rows, correct_flags, load_run, outcome_label, pair_ids, token_totals  # noqa: E402

CATS = ('answerable', 'multi_document', 'follow_up', 'ambiguous', 'unanswerable')


def md(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def main(argv):
    a_path, b_path = (argv + ['eval_results/latest.json', 'eval_results/claude-haiku-5-5/latest.json'][len(argv):])[:2]
    a, b = load_run(a_path.replace('eval_results/', '')), load_run(b_path.replace('eval_results/', ''))
    la, lb = a['meta']['llm'], b['meta']['llm']
    short = lambda s: SYS_LABEL[s].replace(' RAG', '')
    print(f'## Overall: {la} (A) vs {lb} (B)\n')
    print(md(['Metric'] + [f'{short(s)} A' for s in SYSTEMS] + [f'{short(s)} B' for s in SYSTEMS], comparison_rows(a, b)))
    print(f'\nWall time of the full run: A {a["meta"]["wall_time_s"] / 60:.1f} min, B {b["meta"]["wall_time_s"] / 60:.1f} min.')
    print('\n## Token totals for the whole run (sum over 26 questions)\n')
    print(md(['System', f'prompt A', f'completion A', f'LLM calls A', f'prompt B', f'completion B', f'LLM calls B'],
             [[SYS_LABEL[s]] + [f'{v:,}' for v in token_totals(a, s) + token_totals(b, s)] for s in SYSTEMS]))
    print('\n## Agentic vs Traditional, question by question\n')
    for label, run in (('A', a), ('B', b)):
        ids = pair_ids(run)
        fmt_ids = lambda key: ', '.join(ids[key]) or '-'
        print(f'* {label} ({run["meta"]["llm"]}): agentic right and traditional wrong on {len(ids["agentic_only"])} ({fmt_ids("agentic_only")}); '
              f'traditional right and agentic wrong on {len(ids["traditional_only"])} ({fmt_ids("traditional_only")}); '
              f'both right {len(ids["both"])}; both wrong {len(ids["neither"])} ({fmt_ids("neither")}).')
    print('\n## Per question (Y = correct)\n')
    rows = []
    for q in a['by_id']:
        fa, fb = correct_flags(a, q), correct_flags(b, q)
        y = lambda f: ' / '.join('Y' if f[s] else 'n' for s in SYSTEMS)
        rows.append([q, a['by_id'][q]['agentic_rag']['category'], y(fa), y(fb), outcome_label(b['by_id'][q]['agentic_rag'])])
    print(md(['ID', 'Category', 'A: Direct / Trad / Agentic', 'B: Direct / Trad / Agentic', 'B agentic outcome'], rows))


if __name__ == '__main__':
    main(sys.argv[1:])
