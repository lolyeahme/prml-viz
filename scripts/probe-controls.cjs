'use strict';
// Measures which sliders can change what a step shows, to maintain STEP_CONTROLS in src/app.js.
//
// For every module and step the page is put into many configurations (the step's own setup, the
// guided-tour setups, each slider at both ends, and K random configurations). A slider counts as
// "used" when moving it changes the chart, legend, readouts, current-concept box or hand-calculation
// table in at least one configuration. Sliders that never change anything are hidden in that step.
//
// Run after adding a module or changing what a chart draws:
//   node scripts/probe-controls.cjs            prints the measured table and how it differs from the page
//   node scripts/probe-controls.cjs --check    exits 1 when the page's table differs from the measurement
//   node scripts/probe-controls.cjs --k 30     more random configurations (default 12)
// Requires Playwright with Chromium (not an npm dependency; see tests/browser.cjs). Takes a few minutes.
const path = require('node:path');
let chromium;
try { ({ chromium } = require('playwright')); } catch { console.error('SKIP: Playwright is not installed; nothing was measured.'); process.exit(2); }
const url = 'file://' + path.join(path.resolve(__dirname, '..'), 'index.html');
const kIndex = process.argv.indexOf('--k');
const K = kIndex > 0 ? +process.argv[kIndex + 1] : 12;

// Runs inside the page.
function probeStep([m, s, K]) {
  const P = PRML, specs = P.controlSpecs[m];
  let x = 987654321 + s * 104723 + m.length * 104729;
  const rnd = () => { x ^= x << 13; x ^= x >>> 17; x ^= x << 5; x >>>= 0; return x / 4294967296; };
  const snap = () => { try { P.updateExperiment(); } catch { return null; } const g = id => { const e = document.getElementById(id); return e ? e.innerHTML : ''; }; return [g('chart'), g('legend'), g('readouts'), g('current-concept'), g('aid-calc')].join('|'); };
  const grid = (spec, f) => { const [, , mn, mx, st] = spec; return +(mn + Math.round(f * Math.round((mx - mn) / st)) * st).toFixed(10); };
  P.state.aidOpen = true; P.selectStep(m, s); P.setupExperiment();
  const base0 = { ...P.state.params[m] }, bases = [base0];
  const a = P.aidOf(m, s); if (a && a.tour) for (const t of a.tour) bases.push({ ...P.defaults[m], ...t.setup });
  for (const sp of specs) for (const f of [0, 1]) bases.push({ ...base0, [sp[0]]: grid(sp, f) });
  for (let i = 0; i < K; i++) { const b = { ...base0 }; for (const sp of specs) b[sp[0]] = grid(sp, rnd()); bases.push(b); }
  const used = [], t0 = performance.now();
  for (const sp of specs) {
    const k = sp[0]; let hit = false;
    for (const b of bases) {
      if (performance.now() - t0 > 240000) return { timeout: true };
      P.state.params[m] = { ...b }; const ref = snap(); if (ref === null) continue;
      for (const f of [0, 1, 0.5, 0.25]) { const v = grid(sp, f); if (v === b[k]) continue; P.state.params[m] = { ...b, [k]: v }; const r = snap(); if (r !== null && r !== ref) { hit = true; break; } }
      if (hit) break;
    }
    if (hit) used.push(k);
  }
  P.state.params[m] = { ...base0 };
  return { used: used.join(' '), all: specs.map(c => c[0]).join(' ') };
}

(async () => {
  const browser = await chromium.launch(process.env.PRML_CHROMIUM ? { executablePath: process.env.PRML_CHROMIUM } : {});
  const first = await browser.newPage(); await first.goto(url);
  const modules = await first.evaluate(() => Object.keys(PRML.topics));
  const current = await first.evaluate(() => Object.fromEntries(Object.keys(PRML.topics).map(m => [m, [0, 1, 2, 3, 4].map(s => PRML.stepKeys(m, s).join(' '))])));
  await first.close();
  const queue = modules.flatMap(m => [0, 1, 2, 3, 4].map(s => [m, s])), measured = {}, all = {};
  await Promise.all(Array.from({ length: 4 }, async () => {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } }); await page.goto(url);
    while (queue.length) {
      const [m, s] = queue.shift(); const r = await page.evaluate(probeStep, [m, s, K]);
      if (r.timeout) { console.error(`TIMEOUT: ${m} step ${s + 1}`); process.exit(1); }
      (measured[m] = measured[m] || [])[s] = r.used; all[m] = r.all;
    }
    await page.close();
  }));
  await browser.close();
  const literal = '{' + modules.filter(m => measured[m].some(u => u !== all[m])).map(m => m + ":['" + measured[m].join("','") + "']").join(',') + '}';
  const diffs = modules.flatMap(m => measured[m].map((u, s) => u === current[m][s] ? null : `${m} step ${s + 1}: page shows [${current[m][s]}], measured [${u}]`).filter(Boolean));
  const hidden = modules.reduce((n, m) => n + measured[m].reduce((k, u) => k + all[m].split(' ').length - u.split(' ').filter(Boolean).length, 0), 0);
  if (!process.argv.includes('--check')) console.log('const STEP_CONTROLS=' + literal + ';');
  console.log(JSON.stringify({ status: diffs.length ? 'DIFFERENT' : 'SAME', randomConfigurations: K, hiddenPairs: hidden, differences: diffs }, null, 1));
  if (diffs.length && process.argv.includes('--check')) process.exit(1);
})().catch(e => { console.error(e); process.exit(1); });
