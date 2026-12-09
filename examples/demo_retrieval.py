"""Inspect retrieval and evidence grading on a small fictional document collection."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # run from anywhere: make `kbai` importable
from kbai.kb import KnowledgeBase
from kbai.retrieval.retriever import Retriever
from kbai.retrieval.reranker import Reranker
from kbai.retrieval.grader import Grader

DOCUMENTS = {
    'library_loans.txt': 'Undergraduate students may borrow library books for 14 calendar days. Each student may borrow up to five books at once.',
    'library_fees.txt': 'Overdue library books incur a late fee of 2 credits per day. Borrowing privileges resume after outstanding library fees are paid.',
    'lab_access.txt': 'The computer laboratory is open from 9 AM to 5 PM on weekdays. Students must show their student ID to enter.',
    'registration.txt': 'Students must complete course registration before the end of the second teaching week. Registration changes require adviser approval.',
}

CASES = [
    ('Single question', 'For how long may undergraduates keep borrowed books?', [], [True]),
    ('Multi-document question', 'How long can students borrow books and what is the overdue fee?',
     ['How long may undergraduate students borrow books?', 'What is the overdue library book fee per day?'], [True, True]),
    ('Partially answerable question', 'How long can students borrow books and how much does a replacement student ID cost?',
     ['How long may undergraduate students borrow books?', 'What is the cost of a replacement student ID?'], [True, False]),
    ('Unanswerable question', 'What is the cost of a replacement student ID?', [], [False]),
]


def local_llm(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading temporary grader model: {model_name} ({device})', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16 if device == 'cuda' else torch.float32
    ).to(device).eval()

    def generate(prompt):
        text = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        inputs = tokenizer(text, return_tensors='pt').to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=384, do_sample=False)
        reply = tokenizer.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        print('Raw grader output:', reply)
        return reply
    return generate


def show_chunks(chunks, score_key):
    if not chunks:
        print('  No results.')
    for i, c in enumerate(chunks, 1):
        print(f"  {i}. {c['doc_name']} | {score_key}={c[score_key]:.4f} | {c['chunk_id']}")
        print('     ' + c['text'])


def run_demo(kb, reranker, grader=None):
    for name, text in DOCUMENTS.items():
        rec = kb.add_document(name, text.encode('utf-8'))
        if rec.status != 'indexed':
            raise RuntimeError(f'Indexing failed: {name}: {rec.error}')
    print('Index:', kb.stats())
    retriever = Retriever(kb)
    print('\n=== Compare three retrieval modes on the same question ===')
    question = CASES[0][1]
    print('Question:', question)
    for mode in ('semantic', 'keyword', 'hybrid'):
        print('\n' + mode.upper())
        show_chunks(retriever.search(question, top_k=3, mode=mode), 'score')
    print('\nScores from different retrieval methods are not directly comparable.')
    print('Cross-encoder scores are ranking scores, not probabilities.')

    matches = 0
    citation_matches = 0
    expected_sources = [
        {'library_loans.txt'}, {'library_loans.txt', 'library_fees.txt'},
        {'library_loans.txt'}, set(),
    ]
    for i, (label, query, subquestions, expected) in enumerate(CASES):
        print('\n=== ' + label + ' ===', flush=True)
        print('Question:', query)
        # A real Supervisor will supply subquestions. Here they are test inputs.
        candidates = {}
        for q in subquestions or [query]:
            result = retriever.run({'query': q, 'retrieval_mode': 'hybrid', 'top_k': 3})
            if result['status'] != 'ok':
                raise RuntimeError(result['error'])
            for chunk in result['evidence']:
                candidates.setdefault(chunk['chunk_id'], chunk)
        print('Hybrid candidates:', len(candidates))
        ranked = reranker.run({'query': query, 'evidence': list(candidates.values()),
                               'subquestions': subquestions, 'rerank_top_n': 3, 'context_budget': 2000})
        if ranked['status'] != 'ok':
            raise RuntimeError(ranked['error'])
        print('Reranked evidence:')
        show_chunks(ranked['evidence'], 'rerank_score')
        print('Evidence characters:', ranked['context_chars'])
        print('Expected coverage:', expected)
        if grader is None:
            print('Grader not run (use --grade to test a real LLM).')
            continue
        result = grader.run({'query': query, 'evidence': ranked['evidence'], 'subquestions': subquestions})
        if result['status'] != 'ok':
            print('GRADER ERROR:', result['error'])
            continue
        actual = [a['covered'] for a in result['assessments']]
        matched = actual == expected
        matches += int(matched)
        print('Actual coverage:', actual, '|', 'MATCH' if matched else 'MISMATCH')
        print('Sufficient:', result['sufficient'])
        print('Missing information:', result['missing_information'])
        print('Accepted source IDs:', [c['chunk_id'] for c in result['accepted_evidence']])
        sources = {c['doc_name'] for c in result['accepted_evidence']}
        citation_matches += int(sources == expected_sources[i])
        print('Expected source match:', sources == expected_sources[i])
    if grader is not None:
        print(f'\nGrader coverage matched expectations in {matches}/{len(CASES)} cases.')
        print(f'Accepted source sets matched expectations in {citation_matches}/{len(CASES)} cases.')
        print('These four fictional cases do not establish general grading accuracy.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grade', action='store_true', help='Also test a temporary local LLM grader.')
    parser.add_argument('--llm-model', default='Qwen/Qwen3-0.6B', help='Hugging Face chat model for the optional grader.')
    args = parser.parse_args()
    # Use an isolated index so the team knowledge base is never changed.
    with TemporaryDirectory(prefix='task2_demo_') as folder:
        print('Using four fictional test documents and a temporary index.', flush=True)
        kb = KnowledgeBase(data_dir=Path(folder))
        grader = Grader(local_llm(args.llm_model)) if args.grade else None
        run_demo(kb, Reranker(), grader)


if __name__ == '__main__':
    main()
