// Renders each *.svg in this folder to a PNG (2x) with the Node playwright package: NODE_PATH=$(npm root -g) node svg_to_png.js
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const browser = await chromium.launch();
  for (const f of fs.readdirSync(__dirname).filter(f => f.endsWith('.svg'))) {
    const svg = fs.readFileSync(path.join(__dirname, f), 'utf8');
    const m = svg.match(/viewBox="0 0 (\d+) (\d+)"/);
    const [w, h] = [parseInt(m[1]), parseInt(m[2])];
    const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: 2 });
    await page.setContent(`<body style="margin:0;background:#fff">${svg}</body>`);
    await page.screenshot({ path: path.join(__dirname, f.replace('.svg', '.png')), clip: { x: 0, y: 0, width: w, height: h } });
    console.log('wrote', f.replace('.svg', '.png'), w, h);
    await page.close();
  }
  await browser.close();
})();
