"""Build the project report and the five task-explanation PDFs into ./reports.

    python docs/pdf/build_pdfs.py

Needs reportlab (already a requirement), the diagram PNGs (docs/diagrams/*.png, from svg_to_png.js) and the GUI
screenshots (docs/screenshots/*.png). All numbers are read from eval_results/*.json and from pytest collection.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from facts import (ROOT, SYS_LABEL, SYSTEMS, comparison_rows, correct_flags, fmt, load_run, outcome_label, pair_ids, rescored_claim_support,
                   short, summary_rows, token_totals, tests_in)
from pdfkit import Doc, esc

OUT = ROOT / 'reports'
DIAGRAMS, SHOTS = ROOT / 'docs' / 'diagrams', ROOT / 'docs' / 'screenshots'
FOOT = 'Agentic RAG project - '
RUN1, RUN2 = load_run('run1_baseline.json'), load_run('latest.json')
RUN3 = load_run('claude-haiku-5-5/latest.json')       # second model: Claude Haiku 5.5 through the API
RUN4 = load_run('claude-haiku-5-5-fixed/latest.json') # the same after the split_claims fix
SCREENS = [('01-knowledge-base.png', 'Knowledge Base'), ('02-chat.png', 'Chat'), ('03-sources.png', 'Sources'),
           ('04-agent-activity.png', 'Agent Activity'), ('05-retrieval-settings.png', 'Retrieval Settings'), ('06-evaluation.png', 'Evaluation')]

T = {  # tests per task, counted from the repository
    1: tests_in('tests/test_kb.py'),
    2: tests_in('tests/test_retriever.py', 'tests/test_evidence.py'),
    3: tests_in('tests/test_tool_registry.py', 'tests/test_agents.py', 'tests/test_supervisor.py'),
    4: tests_in('tests/test_task4.py'),
    5: tests_in('tests/test_backend_eval.py', 'tests/test_gui.py'),
}
TOTAL = sum(T.values())


def header(doc, title, subtitle):
    doc.p(esc(title), 'title')
    doc.p(esc(subtitle), 'subtitle')


def small_screens(doc, names=None):
    for file, label in SCREENS:
        if names and label not in names:
            continue
        doc.image(str(SHOTS / file), width=15.5 * 28.35, caption=f'{label} screen (real backend, real models)', max_height=17 * 28.35)


# =============================================================================== Task 1
def task1():
    d = Doc(OUT / 'Task1_Knowledge_Base_Explained.pdf', 'Task 1 explained', FOOT + 'Task 1: Knowledge Base and Document Processing')
    header(d, 'Task 1 - Knowledge Base and Document Processing', 'How documents get from a file upload to searchable vectors, and why each step is built the way it is')
    d.h1('1. In one paragraph')
    d.p('The knowledge base turns uploaded PDF and TXT files into small overlapping text chunks, converts every chunk into a '
        'numeric vector with a pretrained embedding model, and stores the vectors and the chunk text on local disk. Every '
        'other part of the system (retrieval, agents, GUI, evaluation) reaches documents only through one class, '
        '<b>KnowledgeBase</b> (<font face="Courier">kbai/kb/knowledge_base.py</font>). Nothing is sent to an online service.')
    d.h1('2. The pipeline, step by step')
    d.table(['Step', 'What happens', 'Where'], [
        ['1 Upload', 'The file is read as bytes. Unsupported types, empty files and unreadable PDFs are rejected with a clear message; a scanned PDF with no text says it may need OCR.', 'kbai/kb/ingestion.py'],
        ['2 Duplicate check', 'The document id is "doc_" + the first 10 hex digits of the SHA-1 of the file content, so the same content uploaded twice is refused (DuplicateDocumentError) even under another name.', 'kbai/kb/knowledge_base.py'],
        ['3 Extract + normalise', 'PDF text is extracted page by page (pypdf); TXT is one page. Text is Unicode-normalised (NFKC), control characters are removed, words hyphenated across line breaks are re-joined, single newlines inside a paragraph become spaces, blank lines are kept as paragraph boundaries.', 'kbai/kb/ingestion.py'],
        ['4 Chunk', 'Text is cut into chunks of about 800 characters with 150 characters of overlap. Cuts prefer a sentence end, then a space, so a chunk rarely stops mid-word. Each chunk remembers its character range and the page(s) it touches.', 'kbai/kb/chunking.py'],
        ['5 Embed', 'Chunks are encoded in batches with sentence-transformers all-MiniLM-L6-v2 (a multilingual model and an offline hashing embedder for tests are also available). Vectors are L2-normalised so cosine similarity is a dot product.', 'kbai/kb/embedder.py'],
        ['6 Store', 'Vectors go into a NumPy matrix (vectors.npy); chunk text and metadata go into chunks.json; both are written to a temporary file and renamed so a crash cannot leave a half-written index.', 'kbai/kb/vector_store.py'],
        ['7 Register', 'documents.json records name, type, size, pages, chunks, status (indexed or failed) and the error text, so the GUI can show why a file failed.', 'kbai/kb/knowledge_base.py'],
    ], widths=[0.14, 0.68, 0.18])
    d.h1('3. What the rest of the system can ask the knowledge base')
    d.table(['Method', 'Purpose'], [
        ['add_document(name, bytes) / add_file(path)', 'ingest and index one file; returns a DocumentRecord (never half-indexed)'],
        ['remove_document(doc_id)', 'delete the file, its pages and its chunks; returns how many chunks were removed'],
        ['list_documents(), stats()', 'registry and counters (documents, chunks, embedding model, needs_rebuild)'],
        ['update_chunking(size, overlap), rebuild_index()', 'change chunk settings (validated: size at least 100, overlap smaller than size) and re-embed from the stored pages without re-parsing the files'],
        ['get_chunks(), get_chunk(id), chunk_exists(id)', 'chunk text and metadata; the citation checker uses chunk_exists to prove a cited chunk is real'],
        ['semantic_search(query, top_k)', 'cosine-ranked chunks with scores (used by the Task 2 retriever)'],
    ], widths=[0.4, 0.6])
    d.h1('4. Storage layout')
    d.code('''data/kb/
  documents.json        registry: name, status, pages, chunks, error
  settings.json         chunk_size / chunk_overlap
  raw/<doc_id>.pdf|txt  the original upload
  pages/<doc_id>.json   normalised extracted pages (so a rebuild needs no re-parsing)
  index/vectors.npy chunks.json index_meta.json''')
    d.p('<b>index_meta.json</b> remembers which embedding model and chunk settings built the index. If either differs from '
        'the current settings, <font face="Courier">needs_rebuild</font> becomes true; the GUI shows a warning and the backend '
        'rebuilds the index before it answers a question, so a stale index is never searched.')
    d.h1('5. Design decisions')
    d.bullets(['<b>One facade.</b> Other code never touches files or vectors; the storage format can change without breaking them.',
               '<b>Keep the extracted pages.</b> Changing chunk size or embedding model only re-chunks and re-embeds; it does not re-read PDFs.',
               '<b>Own vector store.</b> The task rules allow NumPy and pretrained models but not a vector-database framework; a brute-force matrix product is exact and fast enough for hundreds or thousands of chunks.',
               '<b>Failures are data.</b> A bad file produces a record with status "failed" and a readable error rather than an exception that the GUI must catch.',
               '<b>Thread safety.</b> An RLock guards mutations, because Streamlit can run several sessions in one process.'])
    d.h1('6. How it was verified')
    d.p(f'<b>{T[1]} automated tests</b> in <font face="Courier">tests/test_kb.py</font>: text normalisation, chunk overlap and page '
        'tracking, invalid chunk parameters, add / search / remove / reload from disk, invalid and duplicate files, rebuild after a '
        'chunk-size change, and PDF page numbers. The GUI test additionally uploads files through the real screen and checks the '
        'counts. In the final evaluation the knowledge base indexed the 20 evaluation documents into 74 chunks with no failures.')
    d.h1('7. Try it')
    d.code('''streamlit run app.py          # Knowledge Base screen: upload, index, inspect chunks, remove, rebuild
python - <<'EOF'
from kbai.kb import KnowledgeBase
kb = KnowledgeBase("data")
rec = kb.add_document("notes.txt", b"Library books are lent for 21 days.")
print(rec.status, rec.num_chunks, kb.semantic_search("how long can I borrow a book", 3)[0]["text"])
EOF''')
    d.h1('8. Limits')
    d.bullets(['Text-only PDF extraction: no OCR, no table understanding.',
               'The default embedding model is English-oriented (a multilingual option exists but was not evaluated).',
               'Brute-force search is exact but does not scale to very large collections.'])
    return d.build()


# =============================================================================== Task 2
def task2():
    d = Doc(OUT / 'Task2_Retrieval_and_Evidence_Explained.pdf', 'Task 2 explained', FOOT + 'Task 2: Retrieval and Evidence Processing')
    header(d, 'Task 2 - Retrieval and Evidence Processing', 'How the system finds candidate passages, ranks them, and decides whether they are good enough to answer from')
    d.h1('1. In one paragraph')
    d.p('Given a question, three components work in sequence: the <b>Retriever</b> fetches candidate chunks, the <b>Reranker</b> '
        're-scores them with a stronger model and trims them to a size budget, and the <b>Evidence Grader</b> asks the language '
        'model, per sub-question, whether the passages really answer it. Only evidence the Grader accepts may be used to write an '
        'answer. Each component is a separate class with the same interface: <font face="Courier">run(state: dict) -> dict</font> '
        'returning a <font face="Courier">status</font> of ok or error.')
    d.h1('2. Retriever - three ways to search')
    d.table(['Mode', 'How it scores', 'Good at'], [
        ['semantic', 'cosine similarity between the question embedding and every chunk embedding', 'paraphrases ("how long can I keep a book" vs "loan period")'],
        ['keyword', 'TF-IDF vectors (own implementation, standard library only), cosine similarity; chunks with score 0 are dropped', 'exact terms, numbers, names'],
        ['hybrid (default)', 'reciprocal-rank fusion: each ranking contributes 1 / (60 + rank); scores from the two methods are never compared directly', 'robust default: either method can rescue the other'],
    ], widths=[0.18, 0.52, 0.30])
    d.p('Output for each chunk: chunk_id, doc_name, page, text and a score. The Retriever checks that the index is ready and returns '
        'a structured error instead of searching a stale or empty index.')
    d.h1('3. Reranker - a second opinion')
    d.p('Embedding search is fast but coarse. The Reranker scores each (question, chunk) pair with the cross-encoder '
        '<b>ms-marco-MiniLM-L6-v2</b>, which reads both texts together and is considerably more precise. It also: removes repeated '
        'chunk ids and chunks with identical text (keeping the strongest), keeps the top N (default 5), and enforces a <b>context budget</b> '
        '(default 6,000 characters) so the prompt to the language model cannot grow without limit. When there are sub-questions it '
        'keeps the best chunks for each, so one sub-question cannot crowd out another.')
    d.h1('4. Evidence Grader - is it enough?')
    d.p('The Grader sends the sub-questions and the passages to the language model and asks for JSON: for every sub-question, '
        '<font face="Courier">covered</font> (true/false), the <font face="Courier">chunk_ids</font> that support it and, if not covered, '
        '<font face="Courier">missing_information</font> in plain words. The answer is validated strictly:')
    d.bullets(['every sub-question id must appear exactly once;',
               'a chunk id the model invents is rejected;',
               'a "covered" question must cite evidence and report nothing missing; an uncovered one must say what is missing;',
               'invalid output fails closed (status error, no evidence accepted) - it is never turned into a default "sufficient".'])
    d.p('The result separates <b>accepted_evidence</b> (only chunks the Grader cited), <b>sufficient</b>, '
        '<b>missing_subquestions</b> and <b>missing_information</b>. The Supervisor (Task 3) uses the last two to guide a retry. '
        'A technical failure (<font face="Courier">status = error</font>) and a negative judgement (<font face="Courier">sufficient = false</font>) '
        'are deliberately different outcomes.')
    d.callout('<b>Added later (during Task 5):</b> a model reply that is valid JSON but breaks one of these rules now gets <b>one</b> '
              'repair attempt in which the model is shown the validation error and its rejected reply. Real-model testing showed this was needed: '
              'a 1.7B model sometimes marks a question "covered" without citing a chunk. The repair fixed one such case in the evaluation '
              'and failed on two others, where the model repeated the mistake; those runs are reported as failures.')
    d.h1('5. Data flow')
    d.code('''question (+ sub-questions)
   -> Retriever  : top_k candidates per search, mode keyword | semantic | hybrid
   -> Reranker   : cross-encoder scores, de-duplication, top N, context budget
   -> Grader     : per sub-question covered? which chunks? what is missing?
   -> accepted_evidence + sufficient / missing_information   (to the Supervisor)''')
    d.h1('6. Verified how')
    d.p(f'<b>{T[2]} automated tests</b> (<font face="Courier">tests/test_retriever.py</font>, <font face="Courier">tests/test_evidence.py</font>) cover tokenising, '
        'TF-IDF ranking, rank fusion, all three modes, empty and stale indexes, score validation, de-duplication, the context budget, '
        'and the Grader\'s validation rules with scripted model output. A real-model demo (<font face="Courier">examples/demo_retrieval.py</font>) '
        'uses real embeddings and the real cross-encoder. In the final evaluation retrieval found every expected source document for the '
        f'Agentic system (retrieval recall {fmt(RUN2["summary"]["agentic_rag"]["retrieval_recall"])}) and for {fmt(RUN2["summary"]["traditional_rag"]["retrieval_recall"])} of expected '
        'documents with Traditional RAG, which retrieves once and does not rerank.')
    d.h1('7. Limits')
    d.bullets(['The Grader is the same small language model that writes answers, so its strictness varies: in two multi-document questions it kept judging the evidence "not enough" until the retry limit although every expected document had been retrieved.',
               'Reranking runs on the CPU and adds latency; the cross-encoder and embedder are English-oriented.',
               'Chunk-level evidence cannot express table structure.'])
    return d.build()


# =============================================================================== Task 3
def task3():
    d = Doc(OUT / 'Task3_Agents_and_Orchestration_Explained.pdf', 'Task 3 explained', FOOT + 'Task 3: Intelligent Agents and Orchestration')
    header(d, 'Task 3 - Intelligent Agents and Orchestration', 'The Supervisor, Router, Planner and Query Rewriter, the shared state, and the tool registry')
    d.h1('1. In one paragraph')
    d.p('Several small agents each do one job, and a <b>Supervisor</b> decides which one runs next. Agents never talk to each other; '
        'they receive a dictionary, return a dictionary, and the Supervisor validates every field before trusting it. This keeps '
        'control flow in one place that can be read, tested and bounded. No agent framework is used.')
    d.image(str(DIAGRAMS / 'agent_workflow.png'), caption='Agent workflow (generated by docs/diagrams/make_diagrams.py)')
    d.h1('2. The agents of this task')
    d.table(['Agent', 'Question it answers', 'Output', 'If it fails'], [
        ['Router', 'Is this a general question, a question about the documents, or too vague to answer?', 'route: general | knowledge | clarify; is_follow_up; complexity; a clarification question', 'retried once, then fallback route "knowledge"'],
        ['Planner', 'Is it one information need or several? What should be searched?', 'complexity, 2-4 sub-questions, one search query each', 'retried once, then a single search for the original question'],
        ['Query Rewriter', '(a) What does "that" or "and for graduates?" refer to? (b) The search failed - how else can it be asked?', '(a) a standalone question; (b) new queries, never repeating one already tried', '(a) the original question is used; (b) the retrieval mode is switched hybrid -> semantic -> keyword'],
    ], widths=[0.14, 0.34, 0.30, 0.22])
    d.p('The Retriever, Reranker and Grader (Task 2) and the Generator and Verifier (Task 4) are driven by the same Supervisor.')
    d.h1('3. The Supervisor is a state machine')
    d.p('<font face="Courier">Supervisor.decide(state)</font> is a pure function: the current state in, the next step out. It is easy to test '
        'because the same state always gives the same step. The rules, in order:')
    d.bullets(['No route yet -> Router. Route "clarify" -> stop and return the clarifying question.',
               'Route "knowledge" and the knowledge base is empty -> stop with "insufficient evidence".',
               'Follow-up not yet resolved -> Query Rewriter; no plan yet -> Planner.',
               'Searches pending -> Retriever (always through the tool registry); then Reranker; then Grader.',
               'Grader says evidence is missing -> reformulate and search again, unless rounds, or new queries, are exhausted -> stop with "insufficient evidence".',
               'Evidence sufficient (or route "general") -> Generator; then Verifier; "pass" -> done; "revise" -> Generator again; "retrieve_more" -> search again.'])
    d.h2('Limits that guarantee termination')
    d.table(['Limit', 'Default', 'Meaning'], [
        ['max_retrieval_rounds', '3', 'first search plus at most two retries'],
        ['max_agent_retries', '1', 'technical retries of a failing step'],
        ['max_revisions', '2', 'answer revisions the Verifier may request'],
        ['max_steps', '60', 'hard guard against any loop'],
    ], widths=[0.32, 0.12, 0.56])
    d.p('Two kinds of "no answer" are kept apart: <b>failed</b> (a technical failure after retries) and <b>insufficient_evidence</b> '
        '(a decision: the documents do not contain it). The same (query, mode) pair is never searched twice, and evidence accepted in an earlier round is kept.')
    d.h1('4. Shared state and event log')
    d.p('<font face="Courier">SharedState</font> belongs to the Supervisor alone. Agents get a deep copy of only the keys they need, so an agent '
        'cannot change what another agent sees. The state accumulates: route, sub-questions, retrieval attempts, candidates, accepted evidence, '
        'the answer, the verification verdict, counters, and an <b>event list</b> (agent, step, attempt, status, duration, summary) plus '
        'a <b>decision list</b> (what the Supervisor decided and why). The GUI\'s Agent Activity screen is a direct rendering of these two lists.')
    d.h1('5. Tool registry')
    d.p('<font face="Courier">kbai/orchestration/tool_registry.py</font> holds named tools with typed, validated parameters (<font face="Courier">Param</font>) and returns '
        'structured errors instead of raising. Retrieval runs as the tool <font face="Courier">retrieve</font> (and <font face="Courier">get_chunk</font>), '
        'so unknown tools, wrong types and out-of-range values are rejected in one place.')
    d.h1('6. Safe prompting and strict JSON')
    d.p('User text, history and document text are put into prompts as a JSON data block after the marker "Data:" with the instruction that '
        'it is untrusted. Model replies are parsed by <font face="Courier">kbai/llm/llm_json.py</font>: wrong types, unknown enum values, missing fields and oversized text '
        'raise an error. A malformed reply gets one repair attempt (the model sees the error and its rejected reply); there are no silent defaults.')
    d.h1('7. Verified how')
    d.p(f'<b>{T[3]} automated tests</b>: the tool registry, each agent with scripted model output (valid, malformed, hostile), and the Supervisor on '
        'every branch (clarify, general, empty knowledge base, follow-up, retry, exhausted search, revision, step limit, listener errors) with a mutation '
        'check that deliberately breaks the Supervisor to confirm the tests notice. The Router was also measured with the real model on a separate 14-case '
        'check: <b>route 12/14, follow-up detection 14/14, complexity 14/14</b> after one round of prompt revision (the first prompt scored route 7/14); both remaining route misses were vague questions answered instead of clarified. '
        'That check is a development set, not part of the evaluation benchmark.')
    d.h1('8. Limits')
    d.bullets(['With a 1.7B model the Router did not ask for clarification on any of the three ambiguous evaluation questions.',
               'Technical failures are reported, not hidden: 3 of 26 agentic evaluation runs ended as "failed" (see the report).',
               'A retry loop can run all three rounds (3-5 minutes on a CPU) before giving up.'])
    return d.build()


# =============================================================================== Task 4
def task4():
    d = Doc(OUT / 'Task4_Generation_and_Verification_Explained.pdf', 'Task 4 explained', FOOT + 'Task 4: Generator, Verifier, Memory and Citations')
    header(d, 'Task 4 - Generator, Verifier, Memory and Citations', 'How an answer is written from evidence, checked, cited and remembered')
    d.h1('1. In one paragraph')
    d.p('The <b>Generator</b> writes a short answer using only the accepted passages and marks each sentence with the passage it used. '
        'The <b>Verifier</b> then checks the answer: first with rules that need no model (every cited passage must really be accepted evidence), '
        'then by asking the language model whether each claim is supported and the question fully answered. A failing verdict sends the '
        'workflow back for a revision or for more evidence. <b>Conversation memory</b> stores each session so follow-up questions work.')
    d.h1('2. How citations work')
    d.bullets(['The model never sees real chunk ids. It sees aliases <b>S1 ... Sn</b> and writes "... 21 days [S1]".',
               'The Generator rewrites the aliases to <b>[1], [2] ...</b>, where <b>n</b> is the position in a list of real chunk ids (<font face="Courier">citations[n-1]</font>). A marker that matches no source is dropped and logged.',
               'The answer is split into <b>claims</b> (sentence -> the chunk ids it cites). The GUI uses this to show "which source supports which statement".',
               'Because citations are real chunk ids, any of them can be checked against the knowledge base (<font face="Courier">chunk_exists</font>).'])
    d.h1('3. Generator')
    d.table(['Mode', 'Behaviour'], [
        ['knowledge', 'Prompt rules: use only the numbered passages; at most 3 short sentences; never repeat a sentence; end each sentence with its passage id; copy numbers exactly; calculate only from passage numbers; if the passages do not answer, output the single word INSUFFICIENT. The marker INSUFFICIENT (all capitals, anywhere in the reply) means "needs more evidence" and goes back to the Supervisor instead of being shown as an answer.'],
        ['general', 'Brief answer from the model\'s own knowledge, always prefixed "[General knowledge - not from the uploaded documents]", never with citations.'],
        ['revision', 'When the Verifier objects, the previous answer and the reviewer feedback are included in the data block.'],
    ], widths=[0.16, 0.84])
    d.h1('4. Verifier - two layers')
    d.table(['Layer', 'Checks', 'Can the model overrule it?'], [
        ['1 Deterministic', 'answer not empty; knowledge answer cites something; every citation is accepted evidence; every [n] marker has a source; general answer carries the label and cites nothing', 'No. A failed check returns "revise" without any model call.'],
        ['2 Language model', 'per claim: is it supported by its cited passage? Figures in the claim that do not appear in the cited text are flagged for the model. Does the set of claims answer the whole question?', 'This layer is the model\'s judgement; verdict pass | revise | retrieve_more.'],
    ], widths=[0.16, 0.56, 0.28])
    d.p('To keep the prompt short, each passage is sent once and claims refer to it by id (this keeps the Verifier prompt shorter).')
    d.h2('What the verdicts do')
    d.bullets(['<b>pass</b> -> the answer is returned with its sources.',
               '<b>revise</b> -> the Generator tries again with the Verifier\'s reason (at most 2 revisions, then the run is reported as failed).',
               '<b>retrieve_more</b> -> the Supervisor reformulates the search and retrieves again, keeping evidence already accepted.'])
    d.h1('5. Conversation memory')
    d.p('<font face="Courier">ConversationMemory</font> keeps sessions in one JSON file: create, list, delete and clear sessions; append a message with its '
        'metadata (the Supervisor\'s events, sources, claims, usage and timings); read the last messages as history. Writes are atomic; a corrupt file is '
        'treated as empty rather than crashing. The history passed to the Router and Rewriter is capped (last 8 messages, each clipped), so a long chat cannot overflow the prompt. '
        'Sessions are isolated: one conversation\'s history never reaches another (tested).')
    d.h1('6. Model backend')
    d.p('<font face="Courier">kbai/llm/llm_backend.py</font> wraps a local Hugging Face chat model (default Qwen3-1.7B, greedy decoding, reasoning mode off, '
        'any hidden reasoning stripped) in an <b>LLMClient</b> that counts calls, prompt tokens, completion tokens and seconds. One client is shared by every '
        'agent and by all three evaluated systems, so comparisons are fair and costs are measurable. A second backend, <font face="Courier">anthropic:&lt;model&gt;</font>, '
        'sends the same prompts to Claude through the Messages API (needs an API key; no <font face="Courier">temperature</font> is sent because the API rejects it for the model used), '
        'so the whole system, and the evaluation, can be run with a stronger model without changing any agent.')
    d.h1('7. What real-model testing changed')
    d.bullets(['<b>Verifier JSON.</b> The model wrote <font face="Courier">"missing_information":[]"}</font> (a stray quote). Identical retries fail identically under greedy decoding, so every JSON agent now gets one repair attempt that shows the model its error.',
               '<b>Generator style.</b> A first prompt produced rambling, repeated, over-cited answers; the stricter rules above fixed the style. The small model still makes arithmetic and number-selection errors (it used the graduate tuition rate in one question), which the Verifier did not catch.',
               '<b>INSUFFICIENT detection</b> was widened after the model answered "...Therefore, the answer is INSUFFICIENT." instead of replying with the single word.'])
    d.h1('8. Verified how')
    d.p(f'<b>{T[4]} automated tests</b> in <font face="Courier">tests/test_task4.py</font>: alias rewriting, unknown markers, claim splitting, each Generator mode, the '
        'INSUFFICIENT marker, every deterministic Verifier check, shared-passage prompts, the repair attempt (success, bounded, no invented default), memory '
        'persistence and corruption, and integration tests where the real Generator and Verifier run inside the Supervisor.')
    d.h1('9. Limits')
    d.bullets(['The Verifier uses the same small model as the Generator and can pass a wrong answer (see the arithmetic example above).',
               'The faithfulness metric used in the evaluation is lexical: it cannot tell that a number was taken from the wrong row of a passage.'])
    return d.build()


# =============================================================================== Task 5
def task5():
    d = Doc(OUT / 'Task5_GUI_and_Evaluation_Explained.pdf', 'Task 5 explained', FOOT + 'Task 5: GUI, Backend Integration and Evaluation')
    header(d, 'Task 5 - GUI, Backend Integration and Evaluation', 'The six-screen application, the backend facade, and how the three systems were compared')
    d.h1('1. In one paragraph')
    d.p('<font face="Courier">app.py</font> is a Streamlit application with six screens. It talks to one object, <b>AppBackend</b>, which owns the knowledge base, '
        'memory, shared language model, Supervisor and settings. Nothing on the screens is mocked: uploads are really indexed, questions really run through the agents, '
        'and the Evaluation screen really runs the three systems. The same backend is used by <font face="Courier">run_evaluation.py</font> for the full benchmark.')
    d.h1('2. The six screens')
    d.table(['Screen', 'What you can do', 'States handled'], [
        ['Knowledge Base', 'upload PDF/TXT (several at once), index, see a table of documents, inspect chunks, remove (with confirmation), rebuild the index', 'empty KB, per-file success / failure / duplicate / empty file, stale-index warning, progress spinner'],
        ['Chat', 'conversations with memory, new chat, clear history, live agent steps while the answer is produced', 'no documents, clarification, "not enough evidence", failed run, automatic index rebuild'],
        ['Sources', 'the cited passages numbered like [1], [2] in the answer, with document, page, chunk id and score; claim -> source table; verifier verdict', 'answer without citations, no answers yet'],
        ['Agent Activity', 'timeline of every agent step with duration and summary, plan, retrieval attempts, Supervisor decisions, counters, token usage, errors', 'errors and missing information highlighted'],
        ['Retrieval Settings', 'retrieval mode, top-k, rerank size, context budget, chunk size and overlap (changing chunking rebuilds the index)', 'invalid values rejected with a message; nothing is changed on error'],
        ['Evaluation', 'run a sample of the benchmark or load the saved full results; comparison table, per-category scores, side-by-side examples, failed cases, download', 'no saved results, partial run, a failing case never aborts the run'],
    ], widths=[0.15, 0.55, 0.30])
    d.h1('3. The backend facade (AppBackend)')
    d.bullets(['The GUI calls only AppBackend methods: documents, add_files, remove_document, rebuild_index, get_settings / update_settings, sessions, chat, evaluation_context.',
               '<b>Settings are validated before anything changes</b>: whole numbers only (a boolean or "5" is refused), ranges checked, unknown names refused, chunk overlap smaller than chunk size; settings persist across restarts.',
               '<b>Chat never raises for model or index problems.</b> It returns a status (answered, clarification_needed, insufficient_evidence, failed) with a readable message, and records the turn and its metadata in memory.',
               'Empty or oversized uploads, unsupported types and duplicates produce a per-file outcome, not an exception.'])
    d.h1('4. Evaluation design')
    d.p('<b>Dataset.</b> 20 invented university-handbook documents and 26 questions with reference answers: 9 answerable, 6 multi-document, 4 follow-up (with chat history), '
        '3 ambiguous (should trigger a clarifying question) and 4 unanswerable (should trigger abstention). The documents are invented so no model can know the answers from pre-training.')
    d.p('<b>Systems.</b> All use the same language model object, knowledge base and retrieval settings.')
    d.table(['System', 'Pipeline'], [
        ['Direct LLM', 'one prompt, no documents'],
        ['Traditional RAG', 'retrieve top-k -> the same Generator -> answer; no routing, planning, rewriting, reranking, grading, verification or retries'],
        ['Agentic RAG', 'the full Supervisor workflow'],
    ], widths=[0.2, 0.8])
    d.p('<b>Metrics</b> (rule-based; no model is used as judge): correctness (reference key facts present; abstention for unanswerable; clarifying question for ambiguous), '
        'citation validity, claim support (a lexical proxy), source precision, retrieval recall, and efficiency (latency, model calls, agent calls, retrieval rounds, tokens).')
    d.h1('5. Results')
    d.h2('Qwen3-1.7B on a CPU (run 2)')
    d.table(['Metric'] + [SYS_LABEL[s] for s in SYSTEMS], summary_rows(RUN2), widths=[0.40, 0.20, 0.20, 0.20])
    d.callout('<b>Reading the result honestly.</b> On this benchmark, with a 1.7B model on a CPU, <b>Agentic RAG was not better than Traditional RAG</b> '
              f'(correctness {fmt(RUN2["summary"]["agentic_rag"]["correctness"])} vs {fmt(RUN2["summary"]["traditional_rag"]["correctness"])}) and was about 5x slower. Both clearly beat '
              'the Direct LLM. Agentic RAG matched Traditional on single-document questions and retrieved every expected document, but lost points on multi-document and follow-up '
              'questions and on technical failures. The full analysis is in the project report.')
    d.h2('Claude Haiku 5.5 through the API (run 3, same questions and prompts)')
    d.table(['Metric'] + [SYS_LABEL[s] for s in SYSTEMS], summary_rows(RUN3), widths=[0.40, 0.20, 0.20, 0.20])
    s3 = RUN3['summary']
    d.callout(f'<b>With the stronger model the order reversed:</b> Agentic RAG {fmt(s3["agentic_rag"]["correctness"])}, Traditional RAG {fmt(s3["traditional_rag"]["correctness"])}, '
              f'Direct LLM {fmt(s3["direct_llm"]["correctness"])}, at {s3["agentic_rag"]["mean_latency_s"] / s3["traditional_rag"]["mean_latency_s"]:.1f}x the latency of Traditional RAG. '
              'One run per question with default sampling (the API rejects temperature), prompts unchanged from the 1.7B model, so this is a direction, not a significance claim. '
              'Section 7 of the project report compares the two runs.', 'warn')
    d.h1('6. Verified how')
    d.p(f'<b>{T[5]} automated tests</b> (<font face="Courier">tests/test_backend_eval.py</font>, <font face="Courier">tests/test_gui.py</font>): upload outcomes, settings validation and persistence, '
        'chunk-rebuild on settings change, session isolation, empty and stale indexes, the scoring functions for each expected behaviour, the three systems running on the same questions, '
        'one failing case not aborting a run, and headless Streamlit (AppTest) walks through all six screens including a real small evaluation run from the GUI. '
        'The screenshots in the report were captured from the running application with the real models.')
    d.h1('7. Run it')
    d.code('''streamlit run app.py
python run_evaluation.py                   # full benchmark, writes eval_results/latest.json and latest.md
python run_evaluation.py --per-category 1  # quick check
python run_evaluation.py --llm anthropic:claude-haiku-5-5 \\
    --out eval_results/claude-haiku-5-5   # Claude: needs ANTHROPIC_API_KEY
python docs/compare_runs.py                # Qwen vs Claude tables''')
    d.h1('8. Limits')
    d.bullets(['Chat turns run synchronously: the page is busy while the model works (live steps are shown).',
               'The benchmark is small and written by the project team; one run per question; no confidence intervals.',
               'Scoring is rule-based and lenient toward long answers that contain the reference facts.'])
    return d.build()


# =============================================================================== Report
def example(doc, run, qid, note):
    doc.begin_group()
    by = run['by_id'][qid]
    flags = correct_flags(run, qid)
    doc.h2(f'{qid} ({by["agentic_rag"]["category"]}): {by["agentic_rag"]["question"]}')
    doc.p(f'<b>Reference:</b> {esc(short(by["agentic_rag"]["reference_answer"], 240))}', 'cell')
    rows = []
    for s in SYSTEMS:
        r = by[s]
        rows.append([SYS_LABEL[s], 'correct' if flags[s] else 'incorrect', f'{r["run"]["status"]} - {r["efficiency"]["latency_s"]:.0f}s',
                     esc(short(r['run']['answer'] or r['run'].get('error') or '(no answer)', 300))])
    doc.table(['System', 'Verdict', 'Outcome', 'Answer'], rows, widths=[0.14, 0.10, 0.16, 0.60])
    doc.p(note, 'small')
    doc.end_group()


def second_model(d):
    """Section 6 of the report: the same evaluation with Claude Haiku 5.5 (every number from the JSON files)."""
    s2, s3 = RUN2['summary'], RUN3['summary']
    ids2, ids3 = pair_ids(RUN2), pair_ids(RUN3)
    # the narrative below names these questions; fail loudly if a result file changes and the text would be stale
    assert ids3['agentic_only'] == ['q10', 'q13', 'q19', 'q20', 'q21'] and ids3['traditional_only'] == ['q03', 'q25'] and ids3['neither'] == ['q18', 'q22']
    assert outcome_label(RUN3['by_id']['q03']['agentic_rag']) == outcome_label(RUN3['by_id']['q18']['agentic_rag']) == 'failed / revision_limit'
    ncor = lambda run, s: sum(correct_flags(run, q)[s] for q in run['by_id'])
    tok = lambda run, s: sum(token_totals(run, s)[:2])
    lat3 = s3['agentic_rag']['mean_latency_s'] / s3['traditional_rag']['mean_latency_s']
    tok3 = tok(RUN3, 'agentic_rag') / tok(RUN3, 'traditional_rag')
    d.h1('7. Second model: Claude Haiku 5.5')
    d.p('The first evaluation ended with an open question: is the weak showing of Agentic RAG caused by the 1.7B model? To test it, the same evaluation was run again with Claude Haiku 5.5 '
        f'through the Anthropic API (run 3, {RUN3["meta"]["created"][:10]}, {RUN3["meta"]["wall_time_s"] / 60:.1f} minutes of wall time against {RUN2["meta"]["wall_time_s"] / 60:.0f} minutes for the local model). '
        'Only the language model behind the shared client changed: same 20 documents, 26 questions, embedder, reranker, retrieval settings, agent prompts, code and scoring. '
        'Only the invented corpus text and the questions were sent to the API.')
    d.callout('<b>Differences to keep in mind.</b> (1) The output limit is 1024 tokens for Claude against 400 for Qwen. (2) The API <b>rejects the temperature parameter</b> for this model, so Claude ran with default '
              'sampling, not greedy decoding; a rerun may differ (run 4 below is such a rerun, after a bug fix). (3) The prompts were tuned for the 1.7B model and were not changed. (4) Latency compares a network API with a local CPU, '
              'so only the call and token counts are comparable. (5) One run per question and system (run 3; run 4 is a repeat after a fix); the runs were made after the failure analysis of the first two runs was known, so it is not blind. No significance claim is made.', 'warn')
    d.h2('Results: Qwen3-1.7B (A) and Claude Haiku 5.5 (B)')
    short = lambda x: SYS_LABEL[x].replace(' RAG', '').replace(' LLM', '')
    d.table(['Metric'] + [short(x) + ' A' for x in SYSTEMS] + [short(x) + ' B' for x in SYSTEMS], comparison_rows(RUN2, RUN3),
            widths=[0.31, 0.115, 0.115, 0.115, 0.115, 0.115, 0.115])
    d.p(f'Questions answered fully correctly (of 26), Qwen to Claude: Direct LLM {ncor(RUN2, "direct_llm")} to {ncor(RUN3, "direct_llm")}, Traditional RAG {ncor(RUN2, "traditional_rag")} to {ncor(RUN3, "traditional_rag")}, '
        f'Agentic RAG {ncor(RUN2, "agentic_rag")} to {ncor(RUN3, "agentic_rag")}. Totals over the run for Agentic RAG: {token_totals(RUN3, "agentic_rag")[2]} model calls and {tok(RUN3, "agentic_rag"):,} prompt plus completion tokens, '
        f'against {token_totals(RUN3, "traditional_rag")[2]} calls and {tok(RUN3, "traditional_rag"):,} tokens for Traditional RAG.', 'small')
    d.h2('Question by question')
    rows = []
    for q in RUN2['by_id']:
        fa, fb = correct_flags(RUN2, q), correct_flags(RUN3, q)
        y = lambda f: ' / '.join('Y' if f[x] else 'n' for x in SYSTEMS)
        rows.append([q, RUN2['by_id'][q]['agentic_rag']['category'], y(fa), y(fb), outcome_label(RUN3['by_id'][q]['agentic_rag'])])
    d.table(['ID', 'Category', 'Qwen: Direct / Trad / Agentic', 'Claude: Direct / Trad / Agentic', 'Claude agentic outcome'], rows, widths=[0.07, 0.17, 0.25, 0.25, 0.26])
    d.h2('What changed with the stronger model')
    d.bullets([f'<b>The order of the RAG systems reversed.</b> Agentic RAG {fmt(s3["agentic_rag"]["correctness"])} vs Traditional RAG {fmt(s3["traditional_rag"]["correctness"])} '
               f'(Qwen: {fmt(s2["agentic_rag"]["correctness"])} vs {fmt(s2["traditional_rag"]["correctness"])}). Agentic was right where Traditional was wrong on {len(ids3["agentic_only"])} questions '
               f'({", ".join(ids3["agentic_only"])}) and wrong where it was right on {len(ids3["traditional_only"])} ({", ".join(ids3["traditional_only"])}); with Qwen the counts were {len(ids2["agentic_only"])} and {len(ids2["traditional_only"])}. '
               f'The lead is {fmt(s3["agentic_rag"]["correctness"] - s3["traditional_rag"]["correctness"])} in mean score, {ncor(RUN3, "agentic_rag") - ncor(RUN3, "traditional_rag")} questions: a direction, not a demonstrated difference.',
               '<b>Where orchestration helped:</b> q13 (two-part question: the planner\'s second search found the graduate-tuition document that a single retrieval missed), q19 (follow-up: the rewriter resolved "that" to the housing deposit; Traditional RAG, which does not see the history, answered about the acceptance deposit), '
               'q20 and q21 (ambiguous: only the agentic system can ask a clarifying question; Traditional RAG has no such step), and q10 (both computed the right amounts, but only the agentic answer states the 3,500 EGP rate that the scorer requires, so this one is mostly scorer strictness).',
               '<b>Both failed agentic runs (q03, q18) are a pipeline bug, not the model.</b> Claude often writes the citation after the full stop ("... 21 days. [1]"). The claim splitter turns that into an uncited claim plus an empty one, '
               'the Verifier rightly asks for revision, the Generator repeats the format, and the run ends as "failed / revision_limit". Qwen\'s Verifier had passed the same shape of answer. The bug was <b>fixed afterwards</b> (regression tests added); run 3 predates the fix, and run 4 (below) repeats the evaluation with it: both questions are then answered correctly.',
               '<b>q25 (football tryout):</b> the Router chose the general-knowledge route and the agentic system answered from general knowledge instead of abstaining; Traditional RAG abstained. Same mechanism as Qwen\'s q26. '
               '<b>q22</b> (ambiguous appeal deadline): both wrong; the agentic "not enough evidence" message lists the different deadlines it found, but it is not a clarifying question.',
               f'<b>Cost.</b> {fmt(s3["agentic_rag"]["mean_llm_calls"], 1)} model calls per question against {fmt(s3["traditional_rag"]["mean_llm_calls"], 1)}, about {lat3:.1f}x the latency and {tok3:.1f}x the tokens of Traditional RAG. '
               f'Claim support is equal ({fmt(s3["traditional_rag"]["claim_support"])} vs {fmt(s3["agentic_rag"]["claim_support"])}, unchanged by the splitter fix); retrieval recall is unchanged ({fmt(s3["traditional_rag"]["retrieval_recall"])} vs {fmt(s3["agentic_rag"]["retrieval_recall"])}); citation validity stays 1.00.',
               f'<b>Direct LLM</b> {fmt(s3["direct_llm"]["correctness"])}: it hedges and asks for context, which the rule-based scorer credits on ambiguous and unanswerable questions, and two of its correct answers (q02, q17) are generic guesses that happen to contain the key fact.'])
    d.h2('Do the earlier failure causes persist?')
    d.table(['Cause seen with Qwen', 'With Claude Haiku 5.5'], [
        ['Grader too strict (q12, q14 ended as "insufficient evidence" although all documents were retrieved)', 'Not reproduced: both were answered correctly; the retrieval limit was reached only on q22, q23, q26 (q23 and q26 are unanswerable, so abstaining is right).'],
        ['Ambiguous questions never clarified', 'Partly persists: clarified on q20 and q21, not on q22. Traditional RAG never clarifies (no such step).'],
        ['Follow-up rewrite loses a qualifier (q17)', 'Not reproduced: the rewrite kept "graduate" and q17 was correct.'],
        ['Wrong tuition rate in the scholarship calculation (q10)', 'Not reproduced: the agentic answer used 3,500 EGP and gave 26,250 EGP.'],
        ['Grader / Verifier JSON failures', 'Not reproduced: no grader_failed or verifier_failed runs.'],
        ['General-knowledge route answers an institution question', 'Persists (q25; q26 is now correct).'],
        ['(new) Citation after the full stop breaks claim splitting', 'The only two failed agentic runs (q03, q18); a pipeline bug.'],
    ], widths=[0.45, 0.55])
    d.h2('Run 4: the same evaluation after the claim-splitting fix')
    s4, ids4 = RUN4['summary'], pair_ids(RUN4)
    changed4 = [q for q in RUN3['by_id'] if correct_flags(RUN3, q)['agentic_rag'] != correct_flags(RUN4, q)['agentic_rag']]
    assert changed4 == ['q03', 'q18', 'q21'] and ids4['agentic_only'] == ['q10', 'q13', 'q18', 'q19', 'q20'] and ids4['traditional_only'] == ['q25']
    same4 = lambda x: sum(RUN3['by_id'][q][x]['run']['answer'] == RUN4['by_id'][q][x]['run']['answer'] for q in RUN3['by_id'])
    d.p('Run 4 repeats run 3 with the fixed claim splitter and nothing else changed (same model, default sampling, prompts, corpus). Columns A = run 3 (before the fix), B = run 4 (after).')
    d.table(['Metric'] + [short(x) + ' A' for x in SYSTEMS] + [short(x) + ' B' for x in SYSTEMS], comparison_rows(RUN3, RUN4), widths=[0.31, 0.115, 0.115, 0.115, 0.115, 0.115, 0.115])
    d.bullets([f'<b>The fix works:</b> q03 and q18 are now answered, verified and correct; failed agentic runs {s3["agentic_rag"]["failures"]} to {s4["agentic_rag"]["failures"]}. Agentic RAG {fmt(s4["agentic_rag"]["correctness"])} vs Traditional RAG {fmt(s4["traditional_rag"]["correctness"])} '
               f'({ncor(RUN4, "agentic_rag")} vs {ncor(RUN4, "traditional_rag")} questions); right where Traditional was wrong on {len(ids4["agentic_only"])} ({", ".join(ids4["agentic_only"])}), the reverse on {len(ids4["traditional_only"])} ({", ".join(ids4["traditional_only"])}).',
               f'<b>Sampling noise is visible.</b> q21 (ambiguous) flipped from a correct clarification to a retrieval-limit abstention because the Router chose a different route for the identical question; the fix does not touch the Router. '
               f'Between the two runs the answer text differed on {26 - same4("direct_llm")} of 26 Direct LLM, {26 - same4("traditional_rag")} of 26 Traditional and {26 - same4("agentic_rag")} of 26 Agentic questions, although the correctness flags of Direct and Traditional did not change. '
               'So the net agentic change (+2 from the fix, -1 from noise) is not a clean measurement; the ambiguous-category result is the least robust one.',
               'q25 (Router sends the football tryout to the general-knowledge route) and q22 (appeal deadline) fail in both runs.'])
    d.h2('Does Agentic RAG pay off with a capable model?')
    d.p(f'On these 26 questions, qualified yes. With Claude Haiku 5.5 the agentic system had the highest correctness, and its gains sit in the categories that need orchestration '
        f'(multi-document {fmt(s3["agentic_rag"]["by_category"]["multi_document"])} vs {fmt(s3["traditional_rag"]["by_category"]["multi_document"])}, follow-up {fmt(s3["agentic_rag"]["by_category"]["follow_up"])} vs {fmt(s3["traditional_rag"]["by_category"]["follow_up"])}, '
        f'ambiguous {fmt(s3["agentic_rag"]["by_category"]["ambiguous"])} vs {fmt(s3["traditional_rag"]["by_category"]["ambiguous"])}); it was behind on answerable and unanswerable questions because of the two defects above. '
        f'It costs about {lat3:.0f}x the latency and {tok3:.0f}x the tokens. The reversal from Qwen supports the view that the small model was the bottleneck, but one run with default sampling cannot separate "stronger model" from run-to-run variation, '
        'and half of the run-3 agentic misses came from a bug that run 4 shows to be fixed. Run 4 confirms the direction (agentic ahead of Traditional in both Claude runs) but also shows sampling noise on one question. Further repeats and a larger independent question set are the next steps.')


def report():
    d = Doc(OUT / 'Project_Report.pdf', 'Agentic RAG Project Report', FOOT + 'Project report')
    s2, s1 = RUN2['summary'], RUN1['summary']
    d.p('Agentic RAG over a Local Knowledge Base', 'title')
    d.p('Project report: design, implementation, evaluation and limitations (Tasks 1 to 5)', 'subtitle')
    d.p(f'Generated {time.strftime("%Y-%m-%d")} from the repository contents. Evaluation numbers are read from <font face="Courier">eval_results/</font>.', 'small')
    d.h1('Summary')
    d.p('This project builds a document question-answering system from scratch, without an agent framework: a local knowledge base, hybrid retrieval with '
        'reranking and evidence grading, seven cooperating agents under a Supervisor, a Generator and Verifier that produce cited answers, conversation memory, a '
        'six-screen Streamlit application, and an evaluation of three systems (Direct LLM, Traditional RAG, Agentic RAG) on the same 26 questions over 20 documents, '
        'with the same language model for all three: first a local Qwen3-1.7B on a CPU, then Claude Haiku 5.5 through the API.')
    d.bullets([f'<b>{TOTAL} automated tests pass</b> (offline: model doubles, hash embedder, headless GUI).',
               f'<b>Both RAG systems clearly beat the Direct LLM</b> (correctness {fmt(s2["traditional_rag"]["correctness"])} and {fmt(s2["agentic_rag"]["correctness"])} vs {fmt(s2["direct_llm"]["correctness"])}), '
               'and their citations are valid (1.00).',
               f'<b>With the 1.7B model Agentic RAG did not beat Traditional RAG</b>: {fmt(s2["agentic_rag"]["correctness"])} vs {fmt(s2["traditional_rag"]["correctness"])} correctness, '
               f'{s2["agentic_rag"]["failures"]} technical failures out of 26, and {s2["agentic_rag"]["mean_latency_s"] / s2["traditional_rag"]["mean_latency_s"]:.0f}x the latency. It did retrieve every expected '
               f'source document (recall {fmt(s2["agentic_rag"]["retrieval_recall"])} vs {fmt(s2["traditional_rag"]["retrieval_recall"])}).',
               f'<b>With Claude Haiku 5.5 the order reversed</b> (section 7): Agentic RAG {fmt(RUN3["summary"]["agentic_rag"]["correctness"])}, Traditional RAG {fmt(RUN3["summary"]["traditional_rag"]["correctness"])}, Direct LLM {fmt(RUN3["summary"]["direct_llm"]["correctness"])}, '
               f'at about {RUN3["summary"]["agentic_rag"]["mean_latency_s"] / RUN3["summary"]["traditional_rag"]["mean_latency_s"]:.0f}x the latency. One run per question with default sampling, so a direction rather than a proven difference; '
               f'both failed agentic runs of run 3 came from a claim-splitting bug; after the fix, run 4 scores Agentic {fmt(RUN4["summary"]["agentic_rag"]["correctness"])} with no failed runs, with some sampling noise on one question.'])

    d.h1('1. Goals and constraints')
    d.p('Build an Agentic RAG system with: a knowledge base (Task 1); retrieval and evidence processing (Task 2); agents and orchestration (Task 3); generation, '
        'verification, memory and citations (Task 4); a functional GUI with backend integration and a three-way evaluation (Task 5). Rules followed: Python standard library, NumPy, PyTorch '
        'and pretrained models only; no LangChain, LangGraph, CrewAI, AutoGen or LlamaIndex; all model JSON validated; no hard-coded outputs; vectors stored locally; the GUI is not console-only.')

    d.h1('2. System overview')
    d.p('The GUI calls one facade (AppBackend). The Supervisor controls seven agents and reaches retrieval only through a validated tool registry. '
        'One shared language-model client serves every agent and every evaluated system. All state is stored locally as files.')
    d.image(str(DIAGRAMS / 'architecture.png'), caption='System architecture')
    d.table(['Task', 'Delivered', 'Main files', 'Tests'], [
        ['1 Knowledge base', 'ingestion (PDF/TXT), chunking, embeddings, local vector store, rebuild', 'kbai/kb/', str(T[1])],
        ['2 Retrieval + evidence', 'keyword / semantic / hybrid retrieval, cross-encoder reranker, evidence grader', 'kbai/retrieval/retriever.py, kbai/retrieval/reranker.py, kbai/retrieval/grader.py', str(T[2])],
        ['3 Agents + orchestration', 'Supervisor, Router, Planner, Query Rewriter, shared state, tool registry', 'kbai/orchestration/supervisor.py, kbai/agents/router.py, kbai/agents/planner.py, kbai/agents/query_rewriter.py, kbai/orchestration/tool_registry.py', str(T[3])],
        ['4 Generation + verification', 'Generator, Verifier, citations, memory, model backend', 'kbai/agents/generator.py, kbai/agents/verifier.py, kbai/agents/citations.py, kbai/service/memory.py, kbai/llm/llm_backend.py', str(T[4])],
        ['5 GUI + evaluation', 'six screens, backend facade, three-system evaluation, dataset', 'app.py, kbai/service/backend.py, kbai/evaluation.py, eval_data/', str(T[5])],
    ], widths=[0.17, 0.38, 0.35, 0.10])

    d.h1('3. How a question is answered')
    d.p('The Router classifies the message. A document question is planned, searched, reranked and graded; if the evidence is insufficient the query is reformulated '
        '(at most 3 rounds). The Generator writes a cited answer; the Verifier checks it (rules first, then the model) and can send it back for revision or more evidence. '
        'Unanswerable questions end as "insufficient evidence", vague ones as a clarifying question, and technical failures as "failed" - three different outcomes the GUI shows differently.')

    d.image(str(DIAGRAMS / 'agent_workflow.png'), caption='Agent workflow')
    d.h1('4. Dataset and evaluation method')
    d.p('20 invented university-handbook documents (74 chunks) and 26 questions: 9 answerable, 6 multi-document, 4 follow-up, 3 ambiguous, 4 unanswerable, each with a reference '
        'answer, key facts, expected source documents and expected behaviour (answer, clarify or abstain). Invented content means the Direct LLM cannot succeed from memory, so it is a fair no-retrieval control. '
        'All three systems use the same model, knowledge base and retrieval settings (hybrid, top-k 5, chunks 800/150). Scoring is deterministic and rule-based (no model judge): correctness against '
        'the reference key facts or the expected behaviour; citation validity; claim support (lexical proxy); source precision; retrieval recall; and latency, calls and tokens.')

    d.page_break()
    d.h1('5. Results with the local model (Qwen3-1.7B)')
    d.h2('Final run (run 2)')
    d.table(['Metric'] + [SYS_LABEL[s] for s in SYSTEMS], summary_rows(RUN2), widths=[0.40, 0.20, 0.20, 0.20])
    d.h2('How the two runs differ')
    d.p('Run 1 exposed technical defects, so two <b>generic</b> fixes were made and the whole benchmark was run again unchanged: (1) a model reply that is valid JSON but breaks a schema rule '
        'now gets one repair attempt (the model is shown its validation error); (2) the abstention detector now also recognises "not provided in the given passages". '
        'No question-specific change was made, but the fixes were chosen after reading run 1, so run 2 is not a blind test.')
    d.table(['', 'Agentic correctness', 'Agentic failed runs', 'Traditional correctness'],
            [['Run 1 (before fixes)', fmt(s1['agentic_rag']['correctness']), str(s1['agentic_rag']['failures']), fmt(s1['traditional_rag']['correctness'])],
             ['Run 2 (final)', fmt(s2['agentic_rag']['correctness']), str(s2['agentic_rag']['failures']), fmt(s2['traditional_rag']['correctness'])]],
            widths=[0.31, 0.23, 0.23, 0.23])
    gains = [q for q in RUN2['by_id'] if correct_flags(RUN2, q)['agentic_rag'] and not correct_flags(RUN1, q)['agentic_rag']]
    d.p(f'Agentic RAG gained {len(gains)} questions ({", ".join(gains)}) and lost none; the other two systems did not change. q07 had failed with a grader schema error in run 1 and the repair attempt fixed it. '
        'q24 gave the identical answer text in both runs ("... not provided in the given passages. [1]"); only the scoring changed, because the abstention pattern was widened. '
        'So one of the two gains is a real behaviour change and one is a scoring change. The same grader error persisted in q18 and q25 after the repair (the model repeated the mistake), and q22 still failed on invalid verifier JSON.')
    d.h2('Question by question (run 2)')
    rows = []
    for q, by in RUN2['by_id'].items():
        f = correct_flags(RUN2, q)
        a = by['agentic_rag']['run']
        rows.append([q, by['agentic_rag']['category'], 'yes' if f['direct_llm'] else 'no', 'yes' if f['traditional_rag'] else 'no', 'yes' if f['agentic_rag'] else 'no',
                     a['status'] + (f' / {a["code"]}' if a.get('code') and a['status'] != 'answered' else '')])
    d.table(['ID', 'Category', 'Direct', 'Traditional', 'Agentic', 'Agentic outcome'], rows, widths=[0.07, 0.19, 0.10, 0.13, 0.11, 0.40])

    d.h1('6. Analysis of the Qwen runs')
    cs_t, cs_a = rescored_claim_support(RUN2, 'traditional_rag'), rescored_claim_support(RUN2, 'agentic_rag')
    d.callout(f'<b>Correction to the claim-support figures.</b> The saved claim-support numbers ({fmt(s2["traditional_rag"]["claim_support"])} Traditional, {fmt(s2["agentic_rag"]["claim_support"])} Agentic) were computed with a claim splitter that mishandled a citation written after the full stop, '
              f'so for some answers the metric scored an empty sentence. Recomputed offline from the saved answers with the fixed splitter: Traditional {fmt(cs_t[1])}, Agentic {fmt(cs_a[1])}. '
              'The earlier statement that Agentic RAG had higher claim support is therefore <b>not supported</b>; correctness, citation validity and retrieval recall are unaffected (<font face="Courier">python docs/rescore_claim_support.py</font>). The corrected metric still cannot tell a wrong tuition rate from a correct calculation: it marks every derived figure as unsupported.', 'warn')
    d.h2('What worked')
    d.bullets([f'<b>Retrieval and grounding.</b> Agentic recall {fmt(s2["agentic_rag"]["retrieval_recall"])}; citation validity 1.00 for both RAG systems; claim support {fmt(cs_a[1])} for Agentic and {fmt(cs_t[1])} for Traditional after the correction above (lexical proxy).',
               '<b>Single-document questions.</b> Both RAG systems answered all 9 correctly; the Direct LLM answered none (it invents plausible numbers, and even expanded "NVU" as a real university).',
               '<b>Planning helped on exactly one question</b> (q13, a multi-document question that Traditional RAG got wrong). It was the only question where Agentic RAG was right and Traditional RAG was not; it lost four the other way (q12, q14, q17, q26), and failed technically on q18, q22 and q25 (Traditional RAG was also wrong on all three, so these did not cost the agentic system a lead).',
               '<b>Failures are visible.</b> Technical failures were reported as "failed" with the cause, never disguised as answers.'])
    d.h2('What did not work')
    d.bullets(['<b>Over-strict evidence grading.</b> In two multi-document questions the retry loop ran to its limit and answered "not enough evidence" although every expected document had been retrieved; Traditional RAG answered both correctly. Each took 4-5 minutes.',
               f'<b>Technical failures:</b> {s2["agentic_rag"]["failures"]} of 26 agentic runs ended as "failed" (two grader schema errors that the repair did not fix, one verifier JSON error).',
               '<b>Ambiguity.</b> None of the three ambiguous questions triggered a clarifying question in either RAG system. The Direct LLM scored 0.33 here, probably because it has no documents to pull it toward an answer (not tested).',
               '<b>Arithmetic and number selection.</b> A 15-credit-hour scholarship calculation used the wrong tuition rate in both RAG systems; the Verifier passed it and the lexical claim-support metric could not detect it.',
               '<b>Cost.</b> Agentic RAG used about 6 model calls and 4,600 prompt tokens per question against 1 call and 1,100 tokens.'])
    d.h2('Examples')
    example(d, RUN2, 'q13', 'A case where the agentic workflow helped.')
    example(d, RUN2, 'q12', 'A case where the agentic workflow hurt: retrieval found the documents but grading kept rejecting the evidence.')
    example(d, RUN2, 'q10', 'Both RAG systems fail: wrong tuition rate in the calculation.')
    example(d, RUN2, 'q20', 'Ambiguous question ("What is the deadline?"): neither RAG system asked which deadline was meant. The Direct LLM is scored as having clarified because its answer says it lacks context; that is a lenient reading by the rule-based scorer.')
    d.h2('What this does and does not show')
    d.p('The result says that, <b>with this small model and this benchmark</b>, extra orchestration cost more than it returned. It does not show that agentic RAG is worse in general: a larger model would likely '
        'make the Grader, Router and Verifier more reliable. That was tested next (section 7). With 26 questions and one run each, one question moves a category by several points and no significance claim is made.')

    d.page_break()
    second_model(d)

    d.page_break()
    d.h1('8. The application')
    d.p('The six screens below were captured from the running application on the real models (not mocked): the evaluation corpus was uploaded through the real uploader, '
        'a question and a follow-up were asked in one conversation, and the Evaluation screen shows the saved full run.')
    for file, label in SCREENS:
        d.image(str(SHOTS / file), width=12.4 * 28.35, caption=f'{label}')

    d.h1('9. Testing')
    d.table(['Task', 'Test files', 'Tests'], [
        ['1', 'tests/test_kb.py', str(T[1])], ['2', 'tests/test_retriever.py, tests/test_evidence.py', str(T[2])],
        ['3', 'tests/test_tool_registry.py, tests/test_agents.py, tests/test_supervisor.py', str(T[3])], ['4', 'tests/test_task4.py', str(T[4])],
        ['5', 'tests/test_backend_eval.py, tests/test_gui.py', str(T[5])], ['Total', '', str(TOTAL)]], widths=[0.12, 0.70, 0.18])
    d.p('All tests are offline and deterministic. They show that the code does what it specifies (including failure paths, and mutation checks that confirm the tests can fail); they do '
        'not show answer quality with a real model, which the evaluation measures. Real-model behaviour was checked separately: a 14-case routing check '
        '(route 12/14, follow-up detection 14/14, complexity 14/14 after one prompt revision from 7/14), two smoke evaluations and two full evaluations with the local model plus one full evaluation with Claude Haiku 5.5 (the API backend itself is tested with a fake client, no key needed), which found and fixed the JSON-repair and prompt problems described in the task documents.')

    d.h1('10. Limitations')
    d.bullets(['Small local model (Qwen3-1.7B, CPU): arithmetic slips, weak ambiguity detection, a Verifier that shares the Generator\'s blind spots.',
               'Claude runs: two runs with default sampling (the API rejects temperature; one ambiguous question flipped between them), prompts tuned for the small model, a different output limit (1024 vs 400 tokens), latency not comparable; a claim-splitting bug (citation after the full stop) caused both failed agentic runs of run 3 and was fixed before run 4; the Qwen run was not repeated after the fix; the Direct LLM gets credit for generic guesses.',
               'Self-authored, small benchmark (20 short invented documents, 26 questions, one run each); rule-based scoring that is lenient toward long answers; a lexical faithfulness proxy.',
               'Fixes made after reading run 1; the routing prompt was developed on a separate 14-case check one of whose cases coincides with evaluation question q20 (not used as a prompt example).',
               'Agentic latency of about 2 minutes per question on a CPU; retry loops can take 3-5 minutes.',
               'Text-only PDFs (no OCR), English-oriented models, brute-force local vector search, single-user, no authentication.'])
    d.h1('11. Reproducing the work')
    d.code('''python -m pip install -r requirements.txt
python -m pytest -q                      # offline tests
streamlit run app.py                     # the application
python run_evaluation.py                 # full evaluation (about 70 minutes on a CPU)
python run_evaluation.py --llm anthropic:claude-haiku-5-5 \\
    --out eval_results/claude-haiku-5-5   # Claude: needs ANTHROPIC_API_KEY
python docs/compare_runs.py              # Qwen vs Claude tables
python docs/diagrams/make_diagrams.py    # diagrams
python docs/pdf/build_pdfs.py            # these PDFs''')
    d.h1('12. Conclusion')
    d.p('The system meets its functional goals: a working, local, cited, verifiable question-answering application with a transparent agent workflow and a reproducible evaluation. '
        f'Its honest headline results are that grounding in documents matters most (Traditional RAG raised correctness from {fmt(s2["direct_llm"]["correctness"])} to {fmt(s2["traditional_rag"]["correctness"])} with Qwen and from {fmt(RUN3["summary"]["direct_llm"]["correctness"])} to {fmt(RUN3["summary"]["traditional_rag"]["correctness"])} with Claude), '
        f'and that the additional agentic machinery did not pay for itself with a 1.7B model ({fmt(s2["agentic_rag"]["correctness"])} vs {fmt(s2["traditional_rag"]["correctness"])}) but came out ahead with Claude Haiku 5.5 ({fmt(RUN3["summary"]["agentic_rag"]["correctness"])} and, after a claim-splitting fix, {fmt(RUN4["summary"]["agentic_rag"]["correctness"])} in a repeat run, vs {fmt(RUN4["summary"]["traditional_rag"]["correctness"])}), at several times the latency and tokens. '
        'The Claude margin is small (3 to 4 questions of 26), the repeat showed sampling noise on one question, and the benchmark is self-authored, so it is a consistent direction and not a proof. The evidence, the failure cases and the caveats are all included so the claim can be checked; '
        'the next steps are further repeats and a larger independent question set.')
    return d.build()


if __name__ == '__main__':
    for fn in (report, task1, task2, task3, task4, task5):
        print('wrote', fn())
