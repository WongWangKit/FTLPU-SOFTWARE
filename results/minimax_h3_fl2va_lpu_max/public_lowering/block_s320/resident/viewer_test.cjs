// Run the generated standalone Viewer fully offline, including CSV export.
// Requires Node, playwright and EDGE_EXE pointing at a Chromium browser.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL, fileURLToPath} = require('node:url');
const {createHash} = require('node:crypto');
const {chromium} = require('playwright');

const [dir, output, dashboard] = process.argv.slice(2);
const file = path.join(dir, 'pipeline.html');
const read = f => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
const digest = f => createHash('sha256').update(fs.readFileSync(f)).digest('hex');

async function main() {
  const browser = await chromium.launch({executablePath: process.env.EDGE_EXE, headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1600, height: 930}});
    const errors = [];
    page.on('pageerror', err => errors.push(err.message));
    await page.route(/^https?:/, route => route.abort());
    const manifest = read('summary.json');
    const focused = read('focus.json');
    assert.equal(focused.pipeline_sha256, manifest.pipeline_sha256);
    const main = read('ranges.json'), extra = read('viewer-ranges.json');
    const entries = Object.values(focused.windows);
    for (const item of entries) {
      assert.deepEqual(extra[item.label], [item.start, item.end]);
      assert.equal(item.end - item.start, item.net + item.pure_wait);
    }
    assert.deepEqual(Object.entries(extra).slice(0, Object.keys(main).length), Object.entries(main));
    const views = Object.values(extra);
    const stages = Object.entries(manifest.packages);
    const evidence = {browser: browser.version(), file: digest(file), views: []};
    let viewer = pathToFileURL(file).href;
    if (dashboard) {
      await page.goto(pathToFileURL(dashboard).href + '#case=minimax_h3/H3-BLOCK');
      const anchor = page.locator('a[href*="block_s320/"][href*="pipeline.html"]:visible').first();
      await anchor.waitFor({timeout: 15000});
      const href = await anchor.evaluate(x => x.href);
      assert.equal(path.resolve(fileURLToPath(href)), path.resolve(file), 'wrong board link');
      viewer = href;
      evidence.board_link = true;
    }
    const first = entries[0];
    const anchorURL = item => viewer.split('#')[0] + '#range=' + item.start + '-' + item.end;
    await page.goto(anchorURL(first), {waitUntil: 'load', timeout: 180000});
    await page.waitForFunction(() => document.body.dataset.traceReady != null, null, {timeout:360000});
    assert.equal(await page.locator('body').getAttribute('data-trace-ready'), 'true');
    assert.equal(await page.locator('#traceRanges option').count(), views.length + 1);
    const metrics = await page.locator('#traceWindowMetrics table').innerText();
    for (const t of [manifest.net, manifest.total]) {
      assert.ok(metrics.includes(t.cycles.toLocaleString('en-US')));
      for (const field of ['mxm','vxm','mac']) assert.ok(metrics.includes((t[field] * 100).toFixed(3) + '%'));
    }
    const waitRange = async ({start,end}) => {
      await page.waitForFunction(([a,b]) => state.viewStart === a && state.viewEnd === b,
        [start,end], {timeout:15000});
    };
    await waitRange(first);
    evidence.bookmarks = [];
    for (const item of entries) {
      await page.goto(anchorURL(item));
      await waitRange(item);
      const choice = await page.locator('#traceRanges option:checked').textContent();
      assert.equal(choice, item.label);
      evidence.bookmarks.push([choice,item.start,item.end]);
    }
    await page.goto(viewer.split('#')[0] + '#range=1-999999999');
    await waitRange(entries.at(-1));
    await page.goto(viewer.split('#')[0] + '#');
    await page.waitForFunction(() => document.querySelector('#traceRanges').selectedIndex === 0);
    for (let i = 0; i <= views.length; ++i) {
      if (i) await page.locator('#traceRanges').selectOption({index:i});
      const item = await page.evaluate(async () => {
        await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
        const canvas = document.getElementById('waveCanvas');
        const ctx = canvas.getContext('2d');
        const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const rgba = new Uint32Array(data.data.buffer);
        const colors = new Set();
        for(let j = 0; j < rgba.length; j += 7) colors.add(rgba[j]);
        return {events:state.allEvents.length, core:diagnostic.core, range:[state.viewStart,state.viewEnd],
          canvas:[canvas.width,canvas.height], colors:colors.size,
          stages:[...document.querySelectorAll('#traceStageMetrics > div:not([hidden])')].map(e => e.innerText)};
      });
      assert.ok(item.events > 1000 && item.core && item.colors > 12 &&
        item.canvas[0] > 300 && item.canvas[1] > 100, 'empty or sample trace ' + i);
      if (i) assert.deepEqual(item.range, views[i-1]);
      if (i > 0 && i <= stages.length) {
        const [key, stage] = stages[i-1];
        assert.ok(item.stages.length === 1 && item.stages[0].startsWith(key + ' '));
        for (const win of [stage.total, stage.net]) assert.ok(item.stages[0].includes(win.cycles.toLocaleString('en-US')));
      } else assert.equal(item.stages.length, 0);
      evidence.views.push(item);
    }
    evidence.exported = await page.evaluate(async () => {
      const parts = [];
      window.showSaveFilePicker = async () => ({
        createWritable: async () => new WritableStream({write: chunk => {parts.push(chunk);}})
      });
      const button = document.getElementById('traceExport');
      await button.onclick({currentTarget:button});
      const hash = await crypto.subtle.digest('SHA-256', await new Blob(parts).arrayBuffer());
      return Array.from(new Uint8Array(hash), v => v.toString(16).padStart(2, '0')).join('');
    });
    assert.equal(evidence.exported, manifest.pipeline_sha256);
    assert.equal(evidence.exported, digest(path.join(dir, 'runtime.pipeline.csv')));
    assert.deepEqual(errors, []);
    fs.writeFileSync(output, JSON.stringify(evidence, null, 2) + '\n');
    console.log(evidence.browser, evidence.views[0].events, evidence.views.length, 'views checked', evidence.exported);
  } finally {
    await browser.close();
  }
}

main().catch(e => {console.error(e); process.exitCode = 1;});
