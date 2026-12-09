// Captures the six GUI screens from a RUNNING app (real backend, real models).
//
//   KB_DATA_DIR=/tmp/gui_data streamlit run app.py --server.port 8765 --server.headless true &
//   node docs/screenshots/capture_screenshots.js http://localhost:8765 eval_data/corpus
//
// It uploads the evaluation corpus through the real uploader, asks two questions in one conversation (the second is a
// follow-up), then visits every screen. Requires the Node `playwright` package and its chromium.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const url = process.argv[2] || 'http://localhost:8765';
const corpus = process.argv[3] || 'eval_data/corpus';
const outDir = process.argv[4] || __dirname;
const QUESTIONS = [
  'What is the maximum number of credit hours a student can register for in a regular semester?',
  'And what if I am on academic probation?',
];

async function openScreen(page, name) {
  await page.getByTestId('stSidebar').getByText(name, { exact: true }).click();
  await page.waitForTimeout(1500);
}

async function settled(page) {
  // wait until Streamlit is idle: no running indicator, no spinner, no stale (greyed) elements
  await page.waitForFunction(() =>
    !document.querySelector('[data-testid="stStatusWidget"]') &&
    !document.querySelector('[data-stale="true"]') &&
    !/Working on it/.test(document.body.innerText), null, { timeout: 900000 });
  await page.waitForTimeout(1000);
}

async function shot(page, file) {
  await settled(page);
  await page.screenshot({ path: path.join(outDir, file), fullPage: true });
  console.log('saved', file);
}

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 1300 }, deviceScaleFactor: 2 });
  page.setDefaultTimeout(600000);
  await page.goto(url);
  await page.getByRole('heading', { name: 'Knowledge Base' }).waitFor();

  // 1. Knowledge Base: upload the corpus
  const files = fs.readdirSync(corpus).filter(f => f.endsWith('.txt')).map(f => path.join(corpus, f));
  await page.locator('input[type="file"]').setInputFiles(files);
  await page.getByRole('button', { name: 'Index uploaded files' }).click();
  await page.getByText('Indexed', { exact: false }).first().waitFor();
  await page.waitForTimeout(1500);
  await shot(page, '01-knowledge-base.png');

  // 2. Chat: question + follow-up
  await openScreen(page, 'Chat');
  for (const [i, q] of QUESTIONS.entries()) {
    const input = page.locator('textarea[data-testid="stChatInputTextArea"]');
    await input.fill(q);
    await input.press('Enter');
    await page.waitForFunction(n => (document.body.innerText.match(/Status:/g) || []).length >= n, i + 1, { timeout: 900000 });
    await settled(page);
  }
  await shot(page, '02-chat.png');

  // 3. Sources, 4. Agent Activity, 5. Retrieval Settings, 6. Evaluation
  await openScreen(page, 'Sources');
  await shot(page, '03-sources.png');
  await openScreen(page, 'Agent Activity');
  await shot(page, '04-agent-activity.png');
  await openScreen(page, 'Retrieval Settings');
  await shot(page, '05-retrieval-settings.png');
  await openScreen(page, 'Evaluation');
  await page.waitForTimeout(2500);
  await shot(page, '06-evaluation.png');
  await browser.close();
})().catch(err => { console.error(err); process.exit(1); });
