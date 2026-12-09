"""Run the Direct LLM vs Traditional RAG vs Agentic RAG evaluation on the evaluation corpus.

  python run_evaluation.py                       # all questions, real models, results in eval_results/
  python run_evaluation.py --per-category 1      # quick smoke run
  python run_evaluation.py --systems agentic_rag --ids q03 q07

The knowledge base is a separate directory (default ./eval_data/kb_store) so your own documents are untouched.
The same LLM object, knowledge base and retrieval settings are used for all three systems.
Results (JSON + markdown) are written when the run finishes; an interrupted run saves nothing.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from kbai.service.backend import AppBackend
from kbai.evaluation import CATEGORIES, SYSTEMS, evaluate, index_corpus, load_questions, summarize, to_markdown

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--questions', default=str(ROOT / 'eval_data' / 'questions.json'))
    ap.add_argument('--corpus', default=str(ROOT / 'eval_data' / 'corpus'))
    ap.add_argument('--data-dir', default=str(ROOT / 'eval_data' / 'kb_store'))
    ap.add_argument('--out', default=str(ROOT / 'eval_results'))
    ap.add_argument('--llm', default=None, help="e.g. hf:Qwen/Qwen3-1.7B (default: KB_LLM or the built-in default)")
    ap.add_argument('--embedder', default=None, help="'hash' for an offline smoke test; default pretrained MiniLM")
    ap.add_argument('--systems', nargs='+', choices=SYSTEMS, default=list(SYSTEMS))
    ap.add_argument('--categories', nargs='+', choices=CATEGORIES, default=list(CATEGORIES))
    ap.add_argument('--per-category', type=int, default=0, help='limit questions per category (0 = all)')
    ap.add_argument('--ids', nargs='+', default=None)
    args = ap.parse_args(argv)

    questions = [q for q in load_questions(args.questions) if q['category'] in args.categories]
    if args.ids:
        questions = [q for q in questions if q['id'] in args.ids]
    if args.per_category:
        kept, counts = [], {}
        for q in questions:
            counts[q['category']] = counts.get(q['category'], 0) + 1
            if counts[q['category']] <= args.per_category:
                kept.append(q)
        questions = kept
    if not questions:
        print('No questions selected.', file=sys.stderr)
        return 2

    from kbai.llm.llm_backend import create_llm
    be = AppBackend(args.data_dir, llm=create_llm(args.llm), embedder=args.embedder)
    indexed, skipped, failed = index_corpus(be.kb, args.corpus)
    if failed:
        print(f'WARNING: {len(failed)} corpus file(s) failed to index: {failed}', file=sys.stderr)
    if be.kb_stats()['needs_rebuild']:
        be.rebuild_index()
    print(f"KB: {be.kb_stats()['documents']} documents, {be.kb_stats()['chunks']} chunks "
          f"(indexed {indexed}, already present {skipped}); {len(questions)} questions x {len(args.systems)} systems", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    ctx = be.evaluation_context()

    def progress(done, total, qid, system):
        elapsed = time.time() - started
        eta = elapsed / done * (total - done)
        print(f'[{done}/{total}] {qid} {system}  elapsed {elapsed / 60:.1f} min, eta {eta / 60:.1f} min', flush=True)

    results = evaluate(questions, ctx, tuple(args.systems), progress)
    results['meta']['wall_time_s'] = round(time.time() - started, 1)
    (out / 'latest.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    (out / 'latest.md').write_text(to_markdown(results), encoding='utf-8')
    print(to_markdown(results).split('## Failed cases')[0])
    print(f'Saved to {out}/latest.json and latest.md')
    return 0


if __name__ == '__main__':
    sys.exit(main())
