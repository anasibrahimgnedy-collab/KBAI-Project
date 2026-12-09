"""Agentic RAG - Streamlit GUI (Task 5).   Run:  streamlit run app.py

Six screens: Knowledge Base, Chat, Sources, Agent Activity, Retrieval Settings, Evaluation.
Every screen talks to the real AppBackend (knowledge base, Supervisor + agents, LLM) - nothing is mocked.

Environment variables:
  KB_DATA_DIR   where documents, vectors, sessions and settings are stored (default ./data)
  KB_LLM        'hf:<model id>' (default hf:Qwen/Qwen3-1.7B, runs locally via transformers)
  KB_EVAL_DIR   where evaluation results are saved (default ./eval_results)
  KB_EMBEDDER   'hash' for the offline test embedder; default is the pretrained MiniLM model
"""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from kbai.gui import gui_helpers as gh
from kbai.service.backend import AppBackend
from kbai.evaluation import CATEGORIES, SYSTEMS, evaluate, failed_cases, index_corpus, load_questions, to_markdown

ROOT = Path(__file__).resolve().parent
EVAL_DIR = Path(os.environ.get('KB_EVAL_DIR', ROOT / 'eval_results'))
SCREENS = ['Knowledge Base', 'Chat', 'Sources', 'Agent Activity', 'Retrieval Settings', 'Evaluation']
SYSTEM_NAMES = {'direct_llm': 'Direct LLM', 'traditional_rag': 'Traditional RAG', 'agentic_rag': 'Agentic RAG'}


@st.cache_resource(show_spinner='Loading the knowledge base and models (the first start can take a minute)...')
def get_backend():
    return AppBackend(os.environ.get('KB_DATA_DIR', str(ROOT / 'data')), embedder=os.environ.get('KB_EMBEDDER'))


def table(rows, **kwargs):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch', **kwargs)


# ------------------------------------------------------------------ 1. Knowledge Base
def screen_knowledge_base(be):
    st.header('Knowledge Base')
    stats = be.kb_stats()
    a, b, c, d = st.columns(4)
    a.metric('Documents', stats['documents'])
    b.metric('Chunks', stats['chunks'])
    c.metric('Chunk size / overlap', f"{be.kb.chunk_size} / {be.kb.chunk_overlap}")
    d.metric('Embedding model', stats['embedding_model'].split('/')[-1])
    if stats['needs_rebuild']:
        st.warning('The index is out of date (settings or embedding model changed). Rebuild it before asking questions.')

    st.subheader('Upload documents')
    files = st.file_uploader('PDF or TXT files', type=['pdf', 'txt'], accept_multiple_files=True,
                             key=f"uploader_{st.session_state.get('uploader_n', 0)}")
    if st.button('Index uploaded files', type='primary', disabled=not files):
        with st.spinner(f'Indexing {len(files)} file(s)...'):
            st.session_state['kb_outcomes'] = be.add_files([(f.name, f.getvalue()) for f in files])
        st.session_state['uploader_n'] = st.session_state.get('uploader_n', 0) + 1      # empties the uploader
        st.rerun()                                                                         # refresh counts and table
    outcomes = st.session_state.get('kb_outcomes') or []
    if outcomes:
        done = sum(o['ok'] for o in outcomes)
        st.markdown(f'**Last upload: {done} of {len(outcomes)} file(s) indexed.**')
        for o in outcomes if len(outcomes) <= 6 else [o for o in outcomes if not o['ok']]:
            (st.success if o['ok'] else st.error)(f"{o['name']}: {o['message']}")
    st.subheader('Documents')
    docs = be.documents()
    if not docs:
        st.info('The knowledge base is empty. Upload PDF or TXT files above to get started.')
    else:
        table([{'Name': d['name'], 'Type': d['type'], 'Pages': d['pages'], 'Chunks': d['chunks'],
                'Size (KB)': round((d['size_bytes'] or 0) / 1024, 1), 'Status': d['status'], 'Error': d['error'] or '',
                'ID': d['doc_id']} for d in docs])
        by_id = {d['doc_id']: d for d in docs}
        target = st.selectbox('Select a document', list(by_id), format_func=lambda i: by_id[i]['name'])
        left, right = st.columns([1, 1])
        confirm = left.checkbox('Confirm removal of the selected document', key='confirm_remove')
        if right.button('Remove document', disabled=not confirm):
            removed = be.remove_document(target)
            st.session_state['kb_notice'] = f"Removed '{by_id[target]['name']}' and {removed} chunk(s)."
            st.rerun()
        with st.expander('Inspect the chunks of the selected document'):
            for chunk in be.document_chunks(target)[:50]:
                st.markdown(f"**{chunk['chunk_id']}** · page {chunk.get('page') or 'n/a'}")
                st.caption(chunk['text'])
    if st.session_state.get('kb_notice'):
        st.success(st.session_state.pop('kb_notice'))
    st.subheader('Index')
    if st.button('Rebuild index'):
        with st.spinner('Rebuilding the index...'):
            result = be.rebuild_index()
        st.success(f"Index rebuilt: {result['chunks']} chunk(s) from {result['documents']} document(s).")


# ------------------------------------------------------------------ 2. Chat
def current_session(be):
    sessions = be.sessions()
    if st.session_state.get('session_id') not in {s['session_id'] for s in sessions}:
        st.session_state['session_id'] = sessions[0]['session_id'] if sessions else be.new_session()
        sessions = be.sessions()
    return sessions


def render_answer(meta, text):
    st.markdown(text)
    if meta:
        cols = st.columns([1, 1, 1])
        cols[0].caption(f"Status: {gh.status_label(meta.get('status'))}")
        cols[1].caption(f"Route: {meta.get('route') or '-'}")
        cols[2].caption(f"{(meta.get('duration_ms') or 0) / 1000:.1f} s · {meta.get('usage', {}).get('llm_calls', 0)} LLM calls")


def screen_chat(be):
    st.header('Chat')
    sessions = current_session(be)
    ids = [s['session_id'] for s in sessions]
    top = st.columns([3, 1, 1])
    chosen = top[0].selectbox('Conversation', ids, index=ids.index(st.session_state['session_id']),
                              format_func=lambda i: next(f"{s['title']} ({s['messages']} messages)" for s in sessions if s['session_id'] == i))
    st.session_state['session_id'] = chosen
    if top[1].button('New chat', width='stretch'):
        st.session_state['session_id'] = be.new_session()
        st.rerun()
    if top[2].button('Clear history', width='stretch'):
        be.clear_history(chosen)
        st.rerun()

    stats = be.kb_stats()
    if not stats['documents']:
        st.info('Add documents on the Knowledge Base screen first; answers are grounded in your documents.')
    messages = be.messages(chosen)
    if not messages:
        st.caption('Ask a question about your documents. Follow-up questions use this conversation as context.')
    for m in messages:
        with st.chat_message(m['role']):
            if m['role'] == 'assistant':
                render_answer(m.get('meta'), m['content'])
            else:
                st.markdown(m['content'])

    question = st.chat_input('Ask a question about your documents')
    if not question:
        return
    with st.chat_message('user'):
        st.markdown(question)
    with st.chat_message('assistant'):
        feed = st.status('Working on it...', expanded=True)

        def on_event(event):
            feed.write(gh.live_line(event))

        try:
            result = be.chat(chosen, question, on_event=on_event)
        except Exception as exc:                                  # defensive: the backend should not raise
            feed.update(label='Something went wrong', state='error')
            st.error(f'The request could not be completed: {exc}')
            return
        ok = result['status'] in ('answered', 'clarification_needed')
        feed.update(label=f"{gh.status_label(result['status'])} · {result['counters']['agent_calls']} agent calls",
                    state='complete' if ok else 'error', expanded=False)
        if result.get('rebuilt_index'):
            st.info('The index was out of date and has been rebuilt automatically.')
        if result['status'] == 'failed':
            st.error(result['message'])
        elif result['status'] == 'insufficient_evidence':
            st.warning(result['message'])
        render_answer(result, result['message'])


# ------------------------------------------------------------------ 3/4. shared answer picker
def pick_answer(be, key):
    """Returns (meta, message_text, question) of the assistant turn selected by the user, or None."""
    sessions = current_session(be)
    ids = [s['session_id'] for s in sessions]
    sid = st.selectbox('Conversation', ids, index=ids.index(st.session_state['session_id']), key=f'{key}_session',
                       format_func=lambda i: next(s['title'] for s in sessions if s['session_id'] == i))
    messages = be.messages(sid)
    answers = gh.assistant_messages(messages)
    if not answers:
        st.info('No answers yet. Ask a question on the Chat screen first.')
        return None
    labels = {i: f"{gh.question_before(messages, i)[:80]} → {gh.status_label(m['meta'].get('status'))}" for i, m in answers}
    index = st.selectbox('Answer', [i for i, _ in answers][::-1], key=f'{key}_answer', format_func=labels.get)
    message = messages[index]
    return message['meta'], message['content'], gh.question_before(messages, index)


def screen_sources(be):
    st.header('Sources')
    picked = pick_answer(be, 'src')
    if not picked:
        return
    meta, text, question = picked
    st.markdown(f'**Question:** {question}')
    st.markdown(text)
    rows = gh.source_rows(meta.get('sources'), meta.get('citations'))
    if not rows:
        st.info('This answer cites no documents'
                + (' (it was answered from general knowledge).' if meta.get('route') == 'general' else '.'))
        return
    st.subheader(f'{len(rows)} cited source(s)')
    for r in rows:
        with st.expander(f"[{r['ref']}] {r['document']} · page {r['page'] if r['page'] else 'n/a'}", expanded=r['ref'] == 1):
            st.caption(f"Chunk {r['chunk_id']}" + (f" · relevance score {r['score']:.3f}" if isinstance(r['score'], (int, float)) else ''))
            st.write(r['text'])
    claims = gh.claim_rows(meta.get('claims'), meta.get('citations'))
    if claims:
        st.subheader('Which source supports which statement')
        table(claims)
    verification = meta.get('verification') or {}
    if verification:
        st.caption(f"Verifier verdict: {verification.get('verdict', '?')} - {verification.get('reason', '')}")


def screen_activity(be):
    st.header('Agent Activity')
    picked = pick_answer(be, 'act')
    if not picked:
        return
    meta, _, question = picked
    st.markdown(f"**Question:** {question}")
    c = st.columns(4)
    c[0].metric('Outcome', gh.status_label(meta.get('status')))
    c[1].metric('Route', meta.get('route') or '-')
    c[2].metric('Duration', f"{(meta.get('duration_ms') or 0) / 1000:.1f} s")
    c[3].metric('LLM calls', meta.get('usage', {}).get('llm_calls', 0))
    if meta.get('route_summary'):
        st.caption(f"Router: {meta['route_summary']}")
    if meta.get('question_used') and meta['question_used'] != question:
        st.caption(f"Question used for search: {meta['question_used']}")
    st.subheader('Timeline')
    table(gh.event_rows(meta.get('events')))
    if meta.get('subquestions'):
        st.subheader('Plan')
        table([{'ID': s.get('id'), 'Sub-question': s.get('question', s.get('text'))} for s in meta['subquestions']])
    if meta.get('retrieval_attempts'):
        st.subheader('Retrieval attempts')
        table(gh.attempt_rows(meta['retrieval_attempts']))
    if meta.get('decisions'):
        st.subheader('Supervisor decisions')
        table(gh.decision_rows(meta['decisions']))
    left, right = st.columns(2)
    left.subheader('Counters')
    left.dataframe(pd.DataFrame(gh.counters_rows(meta.get('counters'))), hide_index=True, width='stretch')
    right.subheader('Token usage')
    usage = meta.get('usage') or {}
    right.dataframe(pd.DataFrame([{'Item': k.replace('_', ' '), 'Value': v} for k, v in usage.items()]),
                    hide_index=True, width='stretch')
    if meta.get('missing_information'):
        st.warning('Missing information: ' + '; '.join(meta['missing_information']))
    if meta.get('errors'):
        st.subheader('Errors')
        table(meta['errors'])


# ------------------------------------------------------------------ 5. Retrieval Settings
def screen_settings(be):
    st.header('Retrieval Settings')
    cur = be.get_settings()
    modes = ['hybrid', 'semantic', 'keyword']
    with st.form('settings_form'):
        mode = st.selectbox('Retrieval mode', modes, index=modes.index(cur['retrieval_mode']),
                            help='hybrid = keyword + semantic fused; semantic = embeddings only; keyword = TF-IDF only.')
        top_k = st.number_input('Candidates per search (top-k)', 1, 50, cur['top_k'], 1)
        rerank = st.number_input('Passages kept after reranking', 1, 50, cur['rerank_top_n'], 1)
        budget = st.number_input('Context budget (characters sent to the model)', 200, 50000, cur['context_budget'], 100)
        st.markdown('**Chunking** (changing these rebuilds the index)')
        size = st.number_input('Chunk size (characters)', 100, 10000, cur['chunk_size'], 50)
        overlap = st.number_input('Chunk overlap (characters)', 0, 5000, cur['chunk_overlap'], 10)
        submitted = st.form_submit_button('Save settings', type='primary')
    if submitted:
        try:
            with st.spinner('Saving settings...'):
                outcome = be.update_settings(retrieval_mode=mode, top_k=int(top_k), rerank_top_n=int(rerank),
                                             context_budget=int(budget), chunk_size=int(size), chunk_overlap=int(overlap))
            st.success('Settings saved.' + (' The index was rebuilt with the new chunking.' if outcome['rebuilt'] else ''))
        except ValueError as exc:
            st.error(f'Settings were not saved: {exc}')
    st.caption(f"LLM: {be.llm.name} · Embedding model: {be.kb.embedder.model_name} · Reranker: {be.reranker.model_name}")


# ------------------------------------------------------------------ 6. Evaluation
def screen_evaluation(be):
    st.header('Evaluation: Direct LLM vs Traditional RAG vs Agentic RAG')
    st.caption('All three systems use the same questions, the same LLM, the same knowledge base and the same retrieval settings.')
    questions_path = ROOT / 'eval_data' / 'questions.json'
    corpus = ROOT / 'eval_data' / 'corpus'
    try:
        questions = load_questions(questions_path)
    except (OSError, ValueError) as exc:
        st.error(f'The evaluation questions could not be loaded: {exc}')
        return

    saved = gh.load_results(EVAL_DIR / 'latest.json')
    results = st.session_state.get('eval_results') or saved

    with st.expander('Run an evaluation', expanded=results is None):
        st.write(f'{len(questions)} questions in 5 categories. Running the full set on a CPU can take well over half an hour; '
                 'choose a smaller sample for a quick check.')
        cats = st.multiselect('Categories', CATEGORIES, default=list(CATEGORIES))
        limit = st.slider('Questions per category (max)', 1, 10, 2)
        systems = st.multiselect('Systems', SYSTEMS, default=list(SYSTEMS), format_func=SYSTEM_NAMES.get)
        st.info('The evaluation corpus (20 documents) is added to the knowledge base if it is not there yet.')
        if st.button('Run evaluation', type='primary', disabled=not cats or not systems):
            chosen = []
            for c in cats:
                chosen += [q for q in questions if q['category'] == c][:limit]
            bar, note = st.progress(0.0), st.empty()
            try:
                with st.spinner('Preparing the evaluation corpus...'):
                    indexed, skipped, failed = index_corpus(be.kb, corpus)
                if failed:
                    st.warning(f'{len(failed)} corpus file(s) could not be indexed: {failed[:3]}')
                if be.kb_stats()['needs_rebuild']:
                    be.rebuild_index()

                def progress(done, total, qid, system):
                    bar.progress(done / total)
                    note.caption(f'{done}/{total} done · last: {qid} · {SYSTEM_NAMES[system]}')

                results = evaluate(chosen, be.evaluation_context(), tuple(systems), progress)
                EVAL_DIR.mkdir(exist_ok=True)
                (EVAL_DIR / 'latest.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
                (EVAL_DIR / 'latest.md').write_text(to_markdown(results), encoding='utf-8')
                st.session_state['eval_results'] = results
                st.success(f"Finished {len(results['records'])} runs. Results saved to eval_results/latest.json.")
            except Exception as exc:
                st.error(f'The evaluation stopped: {exc}')
    if results is None:
        st.info('No saved results yet. Run an evaluation above, or run `python run_evaluation.py` for the full set.')
        return

    meta = results['meta']
    st.caption(f"Results from {meta['created']} · {meta['questions']} questions · LLM {meta.get('llm', '?')} · "
               f"retrieval {meta.get('retrieval_mode', '?')} (top-k {meta.get('top_k', '?')})")
    summary = results['summary']
    st.subheader('Comparison')
    shown = gh.metric_table(summary)
    table([{(SYSTEM_NAMES.get(k, k)): v for k, v in row.items()} for row in shown])
    st.markdown('**Correctness by question category**')
    table([{(SYSTEM_NAMES.get(k, k)): v for k, v in row.items()} for row in gh.category_table(summary)])
    st.caption('Correctness is rule-based (reference key facts, abstention or clarification). Claim support is a lexical proxy. '
               'N/A = the metric does not apply (Direct LLM has no citations).')

    st.subheader('Examples')
    by_id = {r['id']: r for r in results['records']}
    interesting = gh.disagreement_ids(results) or list(by_id)
    qid = st.selectbox('Question', list(dict.fromkeys(r['id'] for r in results['records'])),
                       index=0, format_func=lambda i: f"{i} {'*' if i in interesting else ''} {by_id[i]['question'][:70]}")
    st.caption('* = the systems disagreed on this question')
    cases = gh.compare_cases(results, qid)
    st.markdown(f"**Question:** {by_id[qid]['question']}  \n**Reference answer:** {by_id[qid]['reference_answer']}")
    cols = st.columns(len(cases))
    for col, (system, rec) in zip(cols, cases.items()):
        with col:
            st.markdown(f"**{SYSTEM_NAMES.get(system, system)}**")
            (st.success if rec['metrics']['correct'] else st.error)('Correct' if rec['metrics']['correct'] else 'Incorrect')
            st.write(rec['run']['answer'] or rec['run'].get('error') or '(no answer)')
            st.caption(f"{rec['run']['status']} · {rec['efficiency']['latency_s']:.1f} s · {rec['efficiency']['llm_calls']} LLM calls")

    st.subheader('Failed cases')
    system = st.selectbox('System', list(summary), format_func=lambda s: SYSTEM_NAMES.get(s, s), key='fail_system')
    fails = failed_cases({'records': [r for r in results['records'] if r['system'] == system]})
    if not fails:
        st.success('No failed cases for this system.')
    else:
        table([{'ID': r['id'], 'Category': r['category'], 'Question': r['question'], 'Status': r['run']['status'],
                'Answer': (r['run']['answer'] or r['run'].get('error') or '')[:200]} for r in fails])
    st.download_button('Download results (JSON)', json.dumps(results, indent=1), file_name='evaluation_results.json')


# ------------------------------------------------------------------ main
def main():
    st.set_page_config(page_title='Agentic RAG', layout='wide')
    st.sidebar.title('Agentic RAG')
    try:
        be = get_backend()
    except Exception as exc:
        st.error(f'The application could not start: {exc}')
        st.stop()
    screen = st.sidebar.radio('Screen', SCREENS, key='screen')
    st.sidebar.divider()
    stats = be.kb_stats()
    st.sidebar.caption(f"{stats['documents']} document(s) · {stats['chunks']} chunk(s)")
    st.sidebar.caption(f'LLM: {be.llm.name}')
    {'Knowledge Base': screen_knowledge_base, 'Chat': screen_chat, 'Sources': screen_sources,
     'Agent Activity': screen_activity, 'Retrieval Settings': screen_settings, 'Evaluation': screen_evaluation}[screen](be)


main()
