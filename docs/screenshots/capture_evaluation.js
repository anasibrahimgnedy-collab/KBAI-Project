// Captures only the Evaluation screen of a RUNNING app (loads the saved result file; no model is called).
//
//   KB_EVAL_DIR=eval_results/claude-haiku-5-5 KB_DATA_DIR=/tmp/gui_eval streamlit run app.py --server.port 8766 --server.headless true &
//   NODE_PATH=$(npm root -g) node docs/screenshots/capture_evaluation.js http://localhost:8766 docs/screenshots/07-evaluation-claude-haiku-5-5.png
const { chromium } = require('playwright');

const url = process.argv[2] || 'http://localhost:8766';
const out = process.argv[3] || 'docs/screenshots/07-evaluation-claude-haiku-5-5.png';

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 1300 }, deviceScaleFactor: 2 });
  page.setDefaultTimeout(120000);
  await page.goto(url);
  await page.getByTestId('stSidebar').getByText('Evaluation', { exact: true }).click();
  await page.waitForTimeout(2500);
  await page.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]') &&
    !document.querySelector('[data-stale="true"]'), null, { timeout: 120000 });
  await page.waitForTimeout(1000);
  await page.screenshot({ path: out, fullPage: true });
  console.log('saved', out);
  await browser.close();
})().catch(err => { console.error(err); process.exit(1); });
