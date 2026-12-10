// Captures every GUI case (screens AND their states: empty, success, error, warning, live progress ...) from RUNNING apps.
//
//   node docs/screenshots/capture_cases.js <phase> <url> [corpus_dir] [fixtures_dir]
//
// phases (each needs its own app instance, see docs/screenshots/cases/README.md for the exact commands):
//   main, kbops, chat, tail   one fresh knowledge base + a real model, run in this order against the SAME app instance:
//           main  empty states of every screen, then uploading (bulk, edge cases, unsupported type)
//           kbops chunk inspector, removal, rebuild
//           chat  Chat, Sources and Agent Activity cases (real Claude Haiku 5.5 answers)
//           tail  Retrieval Settings cases
//           evalrun  a small evaluation run (1 question per category, 3 systems) started from the GUI
//           live  the live step feed while one question is being answered
//   saved   Evaluation screen loaded from a saved full run (examples, failed-case views)
//   failed  the language model cannot be reached (invalid key): the "Failed" chat, activity and sources states
//   stale   index built with another embedding model: "index out of date" warning and the automatic rebuild
//
// Every image is a real screenshot of the running application (no mock-ups). The manifest of what was captured is written to
// docs/screenshots/cases/manifest.json. Requires the Node `playwright` package and its chromium (NODE_PATH=$(npm root -g)).
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const [phase, url, corpus = 'eval_data/corpus', fixtures = 'gui_fixtures'] = process.argv.slice(2);
const outDir = path.join(__dirname, 'cases');
fs.mkdirSync(outDir, { recursive: true });
const manifestPath = path.join(outDir, 'manifest.json');
const manifest = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath, 'utf8')) : [];

const Q = {
  graduate: 'How many credit hours must an undergraduate complete to graduate from NVU?',
  load: 'What is the maximum number of credit hours a student can register for in a regular semester?',
  followUp: 'And what if I am on academic probation?',
  shuttle: 'How often does the campus shuttle run on weekdays?',
  ambiguous: 'What is the deadline?',
  unanswerable: 'What are the fees for a student parking permit?',
  general: 'How can I try out for the university football team?',
};

async function settled(page, timeout = 900000) {
  await page.waitForFunction(() =>
    !document.querySelector('[data-testid="stStatusWidget"]') &&
    !document.querySelector('[data-stale="true"]') &&
    !/Working on it/.test(document.body.innerText), null, { timeout });
  await page.waitForTimeout(900);
}

async function shot(page, file, screen, caption, { raw = false } = {}) {
  if (!raw) await settled(page);
  // Streamlit scrolls inside its own container, so a plain full-page shot would only show one viewport: grow the window to the
  // content height (capped), scroll to the top and shoot. Shots with an open popover (raw) keep the window as it is.
  const base = page.viewportSize();
  if (!raw) {
    const h = await page.evaluate(() => {
      const m = document.querySelector('[data-testid="stMain"]') || document.documentElement;
      m.scrollTop = 0;
      return m.scrollHeight;
    });
    await page.setViewportSize({ width: base.width, height: Math.min(Math.max(base.height, h + 40), 5200) });
    await page.waitForTimeout(500);
    await page.evaluate(() => { const m = document.querySelector('[data-testid="stMain"]'); if (m) m.scrollTop = 0; });
  }
  await page.screenshot({ path: path.join(outDir, file) });
  if (!raw) await page.setViewportSize(base);
  const i = manifest.findIndex(m => m.file === file);
  const entry = { file, screen, case: caption, phase };
  if (i >= 0) manifest[i] = entry; else manifest.push(entry);
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 1));
  console.log('saved', file);
}

async function openScreen(page, name) {
  await page.getByTestId('stSidebar').getByText(name, { exact: true }).click();
  await page.waitForTimeout(1200);
  await settled(page);
}

async function choose(page, label, re, typed) {
  const box = page.locator('[data-testid="stSelectbox"]').filter({ hasText: label }).first();
  await box.scrollIntoViewIfNeeded();
  await box.getByRole('combobox').first().click();
  await page.waitForTimeout(600);
  if (typed) { await box.getByRole('combobox').first().fill(typed); await page.waitForTimeout(500); }  // long lists are virtualised
  await page.getByRole('option', { name: re }).first().click();
  await settled(page);
}

async function ask(page, question, { liveShot } = {}) {
  const count = async () => ((await page.locator('body').innerText()).match(/Status:/g) || []).length;
  const before = await count();
  const input = page.locator('textarea[data-testid="stChatInputTextArea"]');
  await input.fill(question);
  await input.press('Enter');
  if (liveShot) {
    await page.waitForFunction(() => /Working on it/.test(document.body.innerText), null, { timeout: 60000 });
    // wait until the live feed has written a few step lines (the models answer fast, so the window is short)
    await page.waitForFunction(() => {
      const d = [...document.querySelectorAll('details')].find(x => /Working on it/.test(x.innerText));
      return d && d.innerText.split('\n').filter(l => l.trim()).length >= (window.__liveLines || 3);
    }, null, { timeout: 60000, polling: 50 });
    await shot(page, liveShot.file, 'Chat', liveShot.caption, { raw: true });
  }
  await page.waitForFunction(n => (document.body.innerText.match(/Status:/g) || []).length > n, before, { timeout: 900000 });
  await settled(page);
}

async function newChat(page) {
  await page.getByRole('button', { name: 'New chat' }).click();
  await page.waitForTimeout(1200);
  await settled(page);
}

async function setNumber(page, label, value) {
  const field = page.getByLabel(label, { exact: true });
  await field.fill(String(value));
  await field.press('Tab');
}

// ------------------------------------------------------------------------------------------------ phases
async function main(page) {
  // ---- states of every screen while the knowledge base is empty
  await shot(page, 'kb-01-empty.png', 'Knowledge Base', 'Empty knowledge base: zero counters, "upload to get started" hint');
  await openScreen(page, 'Chat');
  await shot(page, 'chat-01-no-documents.png', 'Chat', 'No documents yet: the screen tells the user to add documents first');
  await openScreen(page, 'Sources');
  await shot(page, 'sources-01-no-answers.png', 'Sources', 'No answers yet');
  await openScreen(page, 'Agent Activity');
  await shot(page, 'activity-01-no-answers.png', 'Agent Activity', 'No answers yet');
  await openScreen(page, 'Retrieval Settings');
  await shot(page, 'settings-01-defaults.png', 'Retrieval Settings', 'Default settings (hybrid, top-k 5, chunks 800/150)');
  await openScreen(page, 'Evaluation');
  await shot(page, 'eval-01-no-results.png', 'Evaluation', 'No saved results: the run panel is open and a hint is shown');

  // ---- Knowledge Base: uploading
  await openScreen(page, 'Knowledge Base');
  const corpusFiles = fs.readdirSync(corpus).filter(f => f.endsWith('.txt')).map(f => path.join(corpus, f));
  await page.locator('input[type="file"]').setInputFiles(corpusFiles);
  await page.waitForTimeout(2500);
  await shot(page, 'kb-02-files-selected.png', 'Knowledge Base', '20 files chosen, not yet indexed (the Index button is enabled)');
  await page.getByRole('button', { name: 'Index uploaded files' }).click();
  await page.getByText('Last upload', { exact: false }).first().waitFor({ timeout: 900000 });
  await settled(page);
  await shot(page, 'kb-03-bulk-indexed.png', 'Knowledge Base', 'Bulk upload: "20 of 20 files indexed" (only failures are listed for large uploads), document table filled');

  const edge = ['duplicate_of_library_services.txt', 'empty.txt', 'scanned_page.pdf', 'student_handbook_sample.pdf'].map(f => path.join(fixtures, f));
  await page.locator('input[type="file"]').setInputFiles(edge);
  await page.waitForTimeout(2500);
  await shot(page, 'kb-04-edge-files-selected.png', 'Knowledge Base', 'Four edge-case files chosen: a duplicate, an empty file, a PDF without text, a normal PDF');
  await page.getByRole('button', { name: 'Index uploaded files' }).click();
  await page.getByText('Last upload', { exact: false }).first().waitFor({ timeout: 900000 });
  await settled(page);
  await shot(page, 'kb-05-mixed-outcomes.png', 'Knowledge Base', 'Per-file outcomes: duplicate refused, empty file refused, PDF without text "may need OCR", sample PDF indexed');

  await page.locator('input[type="file"]').setInputFiles([path.join(fixtures, 'notes.docx')]);
  await page.waitForTimeout(2500);
  await shot(page, 'kb-06-unsupported-type.png', 'Knowledge Base', 'Unsupported file type (.docx) is rejected by the uploader');

}

async function kbops(page) {
  // ---- Knowledge Base: inspect, remove, rebuild
  await page.getByText('Select a document').first().waitFor();
  await settled(page);
  await choose(page, 'Select a document', /student_handbook_sample\.pdf/);
  await page.getByText('Inspect the chunks of the selected document').click();
  await page.waitForTimeout(800);
  await shot(page, 'kb-07-inspect-chunks.png', 'Knowledge Base', 'Chunk inspector of a PDF: chunk ids and page numbers');
  await choose(page, 'Select a document', /scanned_page\.pdf/);
  await page.getByText('Confirm removal of the selected document').click();
  await page.waitForTimeout(800);
  await shot(page, 'kb-08-remove-confirm.png', 'Knowledge Base', 'Removal needs an explicit confirmation (the failed scan is selected, its error is in the table)');
  await page.getByRole('button', { name: 'Remove document' }).click();
  await settled(page);
  await shot(page, 'kb-09-removed.png', 'Knowledge Base', 'After removal: confirmation message with the number of chunks removed');
  await page.getByRole('button', { name: 'Rebuild index' }).click();
  await page.getByText('Index rebuilt', { exact: false }).waitFor({ timeout: 900000 });
  await settled(page);
  await shot(page, 'kb-10-rebuilt.png', 'Knowledge Base', 'Rebuild index: success message with chunk and document counts');

}

async function chat(page) {
  // ---- Chat
  await openScreen(page, 'Chat');
  await shot(page, 'chat-02-empty-conversation.png', 'Chat', 'Documents present, empty conversation: the input hint');
  await ask(page, Q.graduate, { liveShot: { delay: 2500, file: 'chat-03-live-progress.png', caption: 'While the agents work: the live step feed (Router, Planner, Retrieval ...) is shown as it happens' } });
  await shot(page, 'chat-04-answered.png', 'Chat', 'Answered: cited answer with status, route, duration and LLM calls');
  await newChat(page);
  await ask(page, Q.load);
  await ask(page, Q.followUp);
  await shot(page, 'chat-05-follow-up.png', 'Chat', 'Follow-up in the same conversation ("And what if I am on academic probation?") resolved from the history');
  await newChat(page);
  await ask(page, Q.shuttle);
  await shot(page, 'chat-06-pdf-source.png', 'Chat', 'Answer from the uploaded PDF');
  await newChat(page);
  await ask(page, Q.ambiguous);
  await shot(page, 'chat-07-clarification.png', 'Chat', 'Ambiguous question: the system asks a clarifying question instead of guessing');
  await newChat(page);
  await ask(page, Q.unanswerable);
  await shot(page, 'chat-08-insufficient-evidence.png', 'Chat', 'Topic not in the documents: "Not enough evidence" warning, no invented answer');
  await newChat(page);
  await ask(page, Q.general);
  await shot(page, 'chat-09-general-knowledge.png', 'Chat', 'General-knowledge route: labelled as not from the uploaded documents (see KNOWN_LIMITATIONS: the Router may choose it for institution questions)');
  const box = page.locator('[data-testid="stSelectbox"]').filter({ hasText: 'Conversation' }).first();
  await box.scrollIntoViewIfNeeded();
  await box.getByRole('combobox').first().click();
  await page.waitForTimeout(800);
  await shot(page, 'chat-10-conversation-list.png', 'Chat', 'Conversation selector open: every conversation with its message count', { raw: true });
  await page.keyboard.press('Escape');
  await settled(page);

  // ---- Chat: clear history
  await openScreen(page, 'Chat');
  await page.getByRole('button', { name: 'Clear history' }).click();
  await settled(page);
  await shot(page, 'chat-11-history-cleared.png', 'Chat', 'After "Clear history": the conversation is empty again');

}

async function view(page, screen, conv, file, caption) {
  // reload first: the Answer picker of this Streamlit version keeps the previous conversation's label when the
  // conversation is switched without a reload (see cases/README.md, "Observed quirks"), so each view starts clean
  await page.reload();
  await page.getByTestId('stSidebar').waitFor();
  await settled(page);
  await openScreen(page, screen);
  await choose(page, 'Conversation', conv);
  await shot(page, file, screen, caption);
}

async function views(page) {
  await openScreen(page, 'Chat');
  await newChat(page);
  await ask(page, Q.general);
  await view(page, 'Sources', /How many credit hours must an undergraduate/, 'sources-02-cited-answer.png', 'Cited sources (expandable passages), which source supports which statement, verifier verdict');
  await view(page, 'Sources', /campus shuttle/, 'sources-03-pdf-page.png', 'Source from a PDF: page number shown');
  await view(page, 'Sources', /What is the deadline/, 'sources-04-no-citations.png', 'Answer without citations (a clarifying question)');
  await view(page, 'Sources', /football team/, 'sources-05-general-knowledge.png', 'General-knowledge answer: "cites no documents (answered from general knowledge)"');
  await view(page, 'Sources', /maximum number of credit hours/, 'sources-06-two-answers-picker.png', 'Conversation with two answers (a question and its follow-up): the Answer picker lists both, newest first');
  await view(page, 'Agent Activity', /How many credit hours must an undergraduate/, 'activity-02-answered.png', 'Answered question: outcome, route, timeline of every agent step, counters, token usage');
  await view(page, 'Agent Activity', /maximum number of credit hours/, 'activity-03-follow-up.png', 'Follow-up (newest answer of a two-question conversation): "Question used for search" shows the rewritten standalone question');
  await view(page, 'Agent Activity', /student parking permit/, 'activity-04-insufficient-evidence.png', 'Not enough evidence: retrieval attempts, Supervisor decisions and the missing information');
  await view(page, 'Agent Activity', /What is the deadline/, 'activity-05-clarification.png', 'Clarification: the Router stops the workflow after one step');
  await view(page, 'Agent Activity', /football team/, 'activity-06-general-knowledge.png', 'General-knowledge route: Router, Generator, Verifier, no retrieval');
  // the conversation list after a fresh page load: every conversation with its message count
  await page.reload();
  await page.getByTestId('stSidebar').waitFor();
  await settled(page);
  await openScreen(page, 'Chat');
  const box = page.locator('[data-testid="stSelectbox"]').filter({ hasText: 'Conversation' }).first();
  await box.getByRole('combobox').first().click();
  await page.waitForTimeout(800);
  await shot(page, 'chat-10-conversation-list.png', 'Chat', 'Conversation selector open: every conversation with its message count', { raw: true });
}

async function tail(page) {
  // ---- Retrieval Settings
  await openScreen(page, 'Retrieval Settings');
  await setNumber(page, 'Candidates per search (top-k)', 7);
  await page.getByRole('button', { name: 'Save settings' }).click();
  await page.getByText('Settings saved', { exact: false }).waitFor();
  await settled(page);
  await shot(page, 'settings-02-saved.png', 'Retrieval Settings', 'Valid change (top-k 7) saved');
  await setNumber(page, 'Chunk size (characters)', 100);
  await setNumber(page, 'Chunk overlap (characters)', 200);
  await page.getByRole('button', { name: 'Save settings' }).click();
  await page.getByText('Settings were not saved', { exact: false }).waitFor();
  await settled(page);
  await shot(page, 'settings-03-invalid.png', 'Retrieval Settings', 'Invalid combination (overlap larger than chunk size) refused with a clear message; nothing changed');
  await setNumber(page, 'Chunk size (characters)', 600);
  await setNumber(page, 'Chunk overlap (characters)', 100);
  await page.getByRole('button', { name: 'Save settings' }).click();
  await page.getByText('index was rebuilt', { exact: false }).waitFor({ timeout: 900000 });
  await settled(page);
  await shot(page, 'settings-04-chunking-rebuild.png', 'Retrieval Settings', 'Chunking change (600/100): saved and the index rebuilt automatically');

}

async function evalrun(page) {
  // ---- Evaluation: run a small sample from the GUI (writes only to the scratch KB_EVAL_DIR of this instance)
  await openScreen(page, 'Evaluation');
  await page.locator('[data-testid="stSlider"] input[type="range"]').focus();
  await page.keyboard.press('ArrowLeft');
  await page.waitForTimeout(600);
  await shot(page, 'eval-02-run-options.png', 'Evaluation', 'Run panel: categories, questions per category (1) and systems');
  await page.getByRole('button', { name: 'Run evaluation' }).click();
  await page.waitForFunction(() => /\d+\/\d+ done/.test(document.body.innerText), null, { timeout: 600000 });
  await page.waitForTimeout(1500);
  await shot(page, 'eval-03-running.png', 'Evaluation', 'A run in progress: progress bar and the last finished question / system', { raw: true });
  await page.getByText('Finished', { exact: false }).first().waitFor({ timeout: 900000 });
  await settled(page);
  await shot(page, 'eval-04-finished.png', 'Evaluation', 'Run finished: results table for the sample (15 runs), saved to disk');
}

async function saved(page) {
  await openScreen(page, 'Evaluation');
  await shot(page, 'eval-05-loaded-results.png', 'Evaluation', 'Saved full run loaded (Claude Haiku 5.5, 26 questions): comparison tables, run panel collapsed');
  await choose(page, 'Question', /q20/, 'q20');
  await shot(page, 'eval-06-example-clarification.png', 'Evaluation', 'Example question where the systems disagree (q20, ambiguous): only Agentic RAG asked a clarifying question and is marked correct');
  await choose(page, 'Question', /q13/, 'q13');
  await shot(page, 'eval-07-example-multi-document.png', 'Evaluation', 'Example (q13, multi-document): only Agentic RAG is marked correct, Direct LLM and Traditional RAG are not');
  await choose(page, 'System', /Agentic RAG/);
  await shot(page, 'eval-08-failed-cases-claude.png', 'Evaluation', 'Failed cases table for Agentic RAG (Claude Haiku 5.5 run): "failed" here means every non-correct run, listed with its status and answer; 3 of 26 questions');
}

async function qwen(page) {
  await openScreen(page, 'Evaluation');
  await choose(page, 'Question', /q18/, 'q18');
  await shot(page, 'eval-09-example-failed-run.png', 'Evaluation', 'Example of a technically failed run (Qwen3-1.7B, q18, Agentic RAG: revision limit reached; this run predates the split_claims fix): the failure is shown, not hidden');
  await choose(page, 'System', /Agentic RAG/);
  await shot(page, 'eval-10-failed-cases-qwen.png', 'Evaluation', 'Failed cases table for Agentic RAG (Qwen3-1.7B run): includes q18 with status "failed" (revision limit; the run predates the split_claims fix)');
}

async function failed(page) {
  await openScreen(page, 'Chat');
  await ask(page, Q.graduate);
  await shot(page, 'chat-12-failed.png', 'Chat', 'The language model cannot be reached (invalid API key): a readable "Failed" message, not a crash');
  await openScreen(page, 'Agent Activity');
  await shot(page, 'activity-07-failed.png', 'Agent Activity', 'Failed run: the timeline and an Errors table show where and why it stopped');
  await openScreen(page, 'Sources');
  await shot(page, 'sources-07-failed.png', 'Sources', 'Failed answer: no sources');
}

async function live(page) {
  // a fresh conversation, so that the screenshot shows the step feed of a single question while it is being answered
  await openScreen(page, 'Chat');
  await newChat(page);
  await ask(page, Q.load, { liveShot: { file: 'chat-03-live-progress.png', caption: 'While the agents work: the live step feed (Router, Planner, Retrieval ...) fills in as each agent finishes' } });
}

async function nofail(page) {
  // a tiny real run (1 answerable question, Traditional + Agentic RAG) where the selected system has no failed case
  await openScreen(page, 'Evaluation');
  for (const c of ['multi_document', 'follow_up', 'ambiguous', 'unanswerable']) await page.getByRole('button', { name: 'Remove ' + c }).click();
  await page.getByRole('button', { name: 'Remove Direct LLM' }).click();
  await page.locator('[data-testid="stSlider"] input[type="range"]').focus();
  await page.keyboard.press('ArrowLeft');
  await page.waitForTimeout(600);
  await page.getByRole('button', { name: 'Run evaluation' }).click();
  await page.getByText('Finished', { exact: false }).first().waitFor({ timeout: 900000 });
  await settled(page);
  await choose(page, 'System', /Agentic RAG/);
  await shot(page, 'eval-11-no-failed-cases.png', 'Evaluation', 'Failed cases view when the selected system has no failed case ("No failed cases for this system."); result of a 2-run GUI evaluation');
}

async function stale(page) {
  await shot(page, 'kb-11-index-out-of-date.png', 'Knowledge Base', 'Index built with another embedding model: warning that it must be rebuilt');
  await openScreen(page, 'Chat');
  await ask(page, Q.graduate);
  await shot(page, 'chat-13-auto-rebuild.png', 'Chat', 'Asking with an out-of-date index: it is rebuilt automatically and the user is told');
}

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 }, deviceScaleFactor: 1.5 });
  page.setDefaultTimeout(180000);
  await page.goto(url);
  await page.getByTestId('stSidebar').waitFor();
  await settled(page);
  await { main, kbops, chat, views, tail, evalrun, live, nofail, saved, qwen, failed, stale }[phase](page);
  await browser.close();
})().catch(err => { console.error(err); process.exit(1); });
