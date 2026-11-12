'use strict';
// Real-browser layout and interaction checks for the generated index.html.
// Requires Playwright with a Chromium build; it is NOT an npm dependency of the
// project. Run: node tests/browser.cjs [--shots <dir>]
// Set PRML_CHROMIUM to a Chromium executable when Playwright's own browser is absent.
const path = require('node:path');
const fs = require('node:fs');
const assert = require('node:assert');

let chromium;
try { ({ chromium } = require('playwright')); } catch {
  console.error('SKIP: Playwright is not installed; real-browser checks were NOT run.');
  process.exit(2);
}

const root = path.resolve(__dirname, '..');
const url = 'file://' + path.join(root, 'index.html');
const shotsIndex = process.argv.indexOf('--shots');
const shotsDir = shotsIndex > 0 ? path.resolve(process.argv[shotsIndex + 1]) : null;
if (shotsDir) fs.mkdirSync(shotsDir, { recursive: true });

const viewports = [[1440, 900], [1024, 768], [390, 844]];
const modules = ['gaussian', 'bayes', 'regression', 'info', 'beta', 'kde', 'blr', 'classification', 'lincls', 'descent', 'nn', 'gp', 'svm', 'rvm', 'pgm', 'sumprod', 'gmm', 'vi', 'mcmc', 'hmc', 'pca', 'ppca', 'hmm', 'kalman', 'ens', 'lt', 'rl', 'ddpm'];

// Runs inside the page: collect layout problems for the current step.
function inspect() {
  const problems = [];
  const doc = document.documentElement;
  if (doc.scrollWidth > doc.clientWidth + 1) problems.push(`page scrolls horizontally (${doc.scrollWidth} > ${doc.clientWidth})`);
  const errors = document.querySelectorAll('.katex-error, .math-error').length;
  if (errors) problems.push(`${errors} math render errors`);
  const svg = document.getElementById('chart').getBoundingClientRect();
  const labels = [...document.querySelectorAll('#chart text, #chart foreignObject .katex-html')]
    .map(e => ({ e, r: e.getBoundingClientRect(), t: (e.textContent || '').trim().slice(0, 24) }))
    .filter(x => x.r.width > 0 && x.r.height > 0);
  for (const { r, t } of labels) {
    if (r.left < svg.left - 1 || r.right > svg.right + 1 || r.top < svg.top - 1 || r.bottom > svg.bottom + 1) problems.push(`label outside chart: ${t}`);
  }
  for (let i = 0; i < labels.length; i++) for (let j = i + 1; j < labels.length; j++) {
    const a = labels[i].r, b = labels[j].r;
    if (Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1) problems.push(`labels overlap: ${labels[i].t} | ${labels[j].t}`);
  }
  for (const fo of document.querySelectorAll('#chart foreignObject')) {
    const k = fo.querySelector('.katex-html');
    if (!k) continue;
    const a = fo.getBoundingClientRect(), b = k.getBoundingClientRect();
    if (b.left < a.left - 1 || b.right > a.right + 1 || b.top < a.top - 1 || b.bottom > a.bottom + 1) problems.push(`math label clipped: ${k.textContent.slice(0, 24)}`);
  }
  if (/NaN|Infinity/.test(document.getElementById('chart').innerHTML)) problems.push('NaN/Infinity in chart');
  for (const m of document.querySelectorAll('.learning-scroll .math-block')) if (m.offsetParent && m.scrollWidth > m.clientWidth + 1) problems.push(`lesson formula needs horizontal scroll: ${m.textContent.slice(0, 24)}`);
  return problems;
}

(async () => {
  const launch = process.env.PRML_CHROMIUM ? { executablePath: process.env.PRML_CHROMIUM } : {};
  const browser = await chromium.launch(launch);
  const failures = [];
  let pages = 0, stepChecks = 0, derivationChecks = 0, aidChecks = 0, networkRequests = 0, codeChecks = '';
  for (const [width, height] of viewports) for (const scheme of ['light', 'dark']) {
    const page = await browser.newPage({ viewport: { width, height }, colorScheme: scheme });
    pages++;
    const consoleErrors = [];
    page.on('console', m => { if (m.type() === 'error') consoleErrors.push(m.text()); });
    page.on('pageerror', e => consoleErrors.push(String(e)));
    // The page must work offline: block and count every non-file request.
    await page.route(u => !u.href.startsWith('file:'), r => { networkRequests++; r.abort(); });
    await page.goto(url);
    if (scheme === 'dark') await page.click('#theme');
    assert.strictEqual(await page.evaluate(() => document.documentElement.classList.contains('dark')), scheme === 'dark');
    for (const module of modules) for (let step = 0; step < 5; step++) {
      await page.evaluate(([m, s]) => { PRML.selectStep(m, s); PRML.setupExperiment(); }, [module, step]);
      const where = `${width}x${height} ${scheme} ${module} step ${step + 1}`;
      for (const p of await page.evaluate(inspect)) failures.push(`${where}: ${p}`);
      stepChecks++;
      if (shotsDir && scheme === 'light' && width !== 1024) await page.screenshot({ path: path.join(shotsDir, `${module}-${step + 1}-${width}.png`), fullPage: true });
    }
    // Beginner aids: every guided-tour sentence and the full hand-calculation table lay out without problems.
    const aidSteps = await page.evaluate(() => Object.entries(PRML.aids).flatMap(([m, A]) => A.map((a, s) => a ? [m, s, a.tour ? a.tour.length : 0, !!a.calc] : null).filter(Boolean)));
    for (const [module, step, n, calc] of aidSteps) {
      await page.evaluate(([m, s]) => { PRML.state.aidOpen = true; PRML.selectStep(m, s); }, [module, step]);
      for (let i = 0; i < n; i++) {
        if (i === 0) await page.click('[data-aid="tour-start"]'); else await page.click('[data-aid="tour-next"]');
        const where = `${width}x${height} ${scheme} ${module} step ${step + 1} tour ${i + 1}`;
        for (const p of await page.evaluate(inspect)) failures.push(`${where}: ${p}`);
        if (await page.evaluate(() => { const a = document.querySelector('.aid'); return !a || a.scrollWidth > a.clientWidth + 1; })) failures.push(`${where}: aid box overflows`);
        aidChecks++;
      }
      if (calc) { await page.click('[data-aid="calc-all"]'); if (await page.evaluate(() => { const t = document.querySelector('.aid-table'); return !t || t.scrollWidth > t.clientWidth + 1 || t.closest('.aid').scrollWidth > t.closest('.aid').clientWidth + 1; })) failures.push(`${width}x${height} ${scheme} ${module} step ${step + 1}: hand-calculation table overflows`); aidChecks++; }
    }
    // Derivation panel: every formula fits its column (long formulas wrap after relations and operators instead of scrolling).
    for (const module of modules) {
      const wide = await page.evaluate(m => { PRML.selectStep(m, 0); document.getElementById('math-tab').click(); const out = [...document.querySelectorAll('#math-view .math-block')].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.textContent.slice(0, 24)); document.getElementById('chart-tab').click(); return out; }, module);
      for (const t of wide) failures.push(`${width}x${height} ${scheme} ${module}: derivation formula needs horizontal scroll: ${t}`);
      derivationChecks++;
    }
    if (consoleErrors.length) failures.push(`${width}x${height} ${scheme}: console errors ${consoleErrors.join(' | ')}`);
    await page.close();
  }

  // Interaction checks at desktop size.
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await page.goto(url);
  // Multi-digit observation index must render as one subscript (m_{12}, not m_1 2).
  await page.evaluate(() => { PRML.selectStep('bayes', 4); PRML.setupExperiment(); });
  const readoutMath = await page.$eval('#readouts', e => [...e.querySelectorAll('annotation')].map(a => a.textContent));
  assert(readoutMath.some(t => t.includes('m_{12}')), 'posterior mean readout uses m_{12}: ' + readoutMath.join(' ; '));
  assert(readoutMath.some(t => t.includes('v_{12}')), 'posterior std readout uses v_{12}: ' + readoutMath.join(' ; '));
  // Neural network: long training runs in the browser reproduce the numbers that tests/smoke.cjs checks in Node (lesson 5 example).
  const nnNums = await page.evaluate(() => { const b = PRML.defaults.nn, r = PRML.nnRun(b, 42), m2 = [1, 2, 3, 4, 5].map(i => PRML.nnAt(PRML.nnRun({ ...b, M: 2, init: i }, 42), 10000)); return { d: [10, 1000, 10000].map(k => PRML.nnAt(r, k).train.toFixed(3)).join(), t: m2.map(s => s.train.toFixed(3)).join(), v: m2.map(s => s.valid.toFixed(3)).join() }; });
  assert.deepStrictEqual(nnNums, { d: '0.156,0.055,0.014', t: '0.043,0.043,0.043,0.043,0.038', v: '0.147,0.144,0.096,0.096,0.190' }, 'neural network numbers match Node');
  // Gaussian mixture EM: the Chromium engine must reproduce the Node lesson numbers (engine-independent exp, rounded data).
  const gmmNums = await page.evaluate(() => { const b = PRML.defaults.gmm, r = PRML.gmmRun(b, 42), f = r.models[50]; return { ll: [1, 5, 10, 35, 50].map(k => r.ll[k].toFixed(2)).join(), m: [...f.pi, ...f.mu, ...f.s].map(v => v.toFixed(3)).join(), sym: PRML.gmmRun({ ...b, init: 0 }, 42).ll[50].toFixed(2), best: PRML.gmmBest(b, 42).toFixed(2), cross: PRML.gmmCrossing(r.data, PRML.gmmBest(b, 42)).toFixed(2) }; });
  assert.deepStrictEqual(gmmNums, { ll: '-442.71,-438.70,-420.06,-416.61,-416.60', m: '0.568,0.432,10.086,13.845,0.919,1.551', sym: '-444.45', best: '-416.60', cross: '-13.03' }, 'GMM numbers in Chromium');
  // Gaussian process: Chromium must reproduce the Node lesson numbers (engine-independent kernel, rounded data).
  const gpNums = await page.evaluate(() => { const b = PRML.defaults.gp, r = PRML.gpFit(b, 42), rows = PRML.gpEvidenceCurve(b, 42), best = rows.reduce((m, q) => q.evidence > m.evidence ? q : m), q = r.predict(1.15), s = PRML.gpPrior(0.1, 42, 1)[0]; return { fit: [r.train, r.valid, r.evidence].map(v => v.toFixed(4)).join(), best: [best.lg, best.evidence, best.valid].map(v => v.toFixed(3)).join(), pred: [q.m, Math.sqrt(q.vt)].map(v => v.toFixed(4)).join(), prior: s[40].toFixed(6) }; });
  assert.deepStrictEqual(gpNums, { fit: '0.0096,0.1121,-9.2941', best: '-0.600,-6.438,0.072', pred: '0.0092,0.9933', prior: '0.761977' }, 'GP numbers in Chromium');
  // SVM solutions recomputed in Chromium (SMO uses arithmetic only; the Gaussian kernel uses the engine-independent exp).
  const svmNums = await page.evaluate(() => { const b = PRML.defaults.svm, h = PRML.svmHard(b, 42), s = PRML.svmSoft(b, 42), k = PRML.svmKernel(b, 42); return { hard: [h.nw, h.b, ...Array.from(h.a).filter(v => v > 1e-6)].map(v => v.toFixed(6)).join(), soft: [s.margin, s.b, s.dual].map(v => v.toFixed(6)).join(), rbf: [k.b, k.dual, k.valid].map(v => v.toFixed(6)).join() }; });
  assert.deepStrictEqual(svmNums, { hard: '1.097008,-0.280671,0.259920,0.341794,0.601714', soft: '0.478987,0.071484,8.214856', rbf: '-0.435116,14.153465,0.945000' }, 'SVM numbers in Chromium');
  // Graphical-model numbers recomputed in Chromium.
  const viNums = await page.evaluate(() => { const b = PRML.viBound(.3, 0, 1), q = PRML.viFitQP(.3, -1.5, .6), pq = PRML.viFitPQ(.3), st = PRML.viGaussStats(PRML.viGaussData(10, 42)), vb = PRML.viVB(st, 12).q, E = PRML.viExact(st); return { bound: [b.lnpx, b.L, b.kl].map(v => v.toFixed(6)).join(), fit: [q.m, q.s, q.kl, pq.m, pq.s].map(v => v.toFixed(4)).join(), mf: PRML.viMeanField(.8, 4).kls[4].toFixed(6), gauss: [vb.a / vb.b, 1 / Math.sqrt(vb.lam), E.a / E.b, Math.sqrt(E.b / (E.l * (E.a - 1)))].map(v => v.toFixed(6)).join() }; });
  assert.deepStrictEqual(viNums, { bound: '-1.974605,-2.640082,0.665477', fit: '-1.1109,0.4846,0.8459,0.2472,1.2669', mf: '1.035114', gauss: '3.723408,0.163068,3.723407,0.181870' }, 'variational-inference numbers in Chromium');
  const mcNums = await page.evaluate(() => { const R = PRML.mcReject(3, 1.5, 300, 42), M = PRML.mcMetro2(.9, .3, 300, [-2, -2], 42), G = PRML.mcGibbs2(.9, 300, [-2, -2], 42), L = PRML.mcMetro1(3, .3, 2000, -2, 42), D = PRML.mcDirect(3, 2000, 8, 42); return { direct: PRML.mcRunning(D[0])[299].toFixed(9), rej: [R.k.toFixed(6), R.pts.filter(p => p.acc).length].join(), mh: [M.acc, ...M.path[300]].map(v => v.toFixed(6)).join(), gibbs: G.full[300].map(v => v.toFixed(6)).join(), mh1: [L.switches, L.right.toFixed(6), L.zs[2000].toFixed(6)].join() }; });
  assert.deepStrictEqual(mcNums, { direct: '-0.436565103', rej: '3.959737,91', mh: '0.700000,0.949267,0.489065', gibbs: '-2.429128,-2.200772', mh1: '5,0.065500,0.880490' }, 'sampling numbers in Chromium');
  const ensNums = await page.evaluate(() => { const B = PRML.ensBag(42, 50, 1), C = PRML.ensAdaCurve(42, 150, .05), T = PRML.ensTreeEval(42, 4, .05); return { bag: [B.curve[19].eav, B.curve[19].ecom, B.single].map(v => v.toFixed(9)).join(), ada: [C.A.rounds[9].alpha, C.out[149].exp, C.out[149].test].map(v => v.toFixed(9)).join(), tree: [T.leaves.length, T.train, T.test].join() }; });
  assert.deepStrictEqual(ensNums, { bag: '0.071236667,0.013761369,0.012981835', ada: '0.481461899,0.178606512,0.196000000', tree: '9,0.9166666666666666,0.8585' }, 'combining-model numbers in Chromium');
  const ltNums = await page.evaluate(() => { const R = PRML.ltRuns(42, 200, 2000), G = PRML.ltGuessers(42, 1000, 200), S = PRML.ltSrm(42, 500, .05); return { runs: [R[0][199], R[7][1999]].map(v => v.toFixed(9)).join(), guess: Math.min(...G).toFixed(9), dich: [PRML.ltDichotomies(5, 1).count, PRML.ltPacN(3, .1, .1).toFixed(6)].join(), srm: [S[4].train, S[4].test, S[4].bound].map(v => v.toFixed(9)).join() }; });
  assert.deepStrictEqual(ltNums, { runs: '0.165000000,0.202000000', guess: '0.375000000', dich: '18,29299.433066', srm: '0.078000000,0.103250000,0.428800491' }, 'learning-theory numbers in Chromium');
  const rlNums = await page.evaluate(() => { const V = PRML.rlValueIter(.9, .2, 200).hist[200], L = PRML.rlQLearn(42, .9, .2, .1, .1, 2000), E = PRML.rlEpisode(43, .2); return { vi: [V[0], V[11]].map(v => v.toFixed(9)).join(), ql: [L.snaps[200][0][0], L.rets[1999], PRML.rlCurve(L, .9, .2)[30]].map(v => v.toFixed(9)).join(), ep: [E.rew.length, PRML.rlReturn(E.rew, .9).toFixed(9)].join() }; });
  assert.deepStrictEqual(rlNums, { vi: '0.025168434,9.480140928', ql: '-0.453264301,-2.621320737,-0.276594041', ep: '31,-4.254346950' }, 'reinforcement-learning numbers in Chromium');
  const ddNums = await page.evaluate(() => { const S = PRML.ddSample(42, 1), P = PRML.ddPost(5, .5263, .5); return { ab: PRML.DD_ABAR[200].toFixed(9), post: [P.mu, P.v].map(v => v.toPrecision(9)).join(), train: PRML.ddTrain(42, 200).loss.toFixed(9), smp: PRML.ddSpread(S.X, S.n, 0).toFixed(9), eps: PRML.ddEps([.6, -.2], 200).map(v => v.toFixed(9)).join() }; });
  assert.deepStrictEqual(ddNums, { ab: '0.659038508', post: '0.519541324,0.000133516938', train: '0.582192277', smp: '0.058518720', eps: '0.735628246,-0.297948749' }, 'diffusion numbers in Chromium');
  const blrNums = await page.evaluate(() => { const L = PRML.blrData(42, 'line', 2), P = PRML.blrPost(L, 'line', 2, 25), S = PRML.blrData(42, 'sin', 25), G = PRML.blrData(42, 'grid', 10), C = PRML.blrAlphaCurve(42, 25, 25), Q = PRML.blrPost(S, 'gaussb', 2, 25); return { post: P.m.map(v => v.toFixed(9)).join(), pred: PRML.blrPredict(PRML.blrPost(S, 'gauss', 2, 25), .5).v.toFixed(9), kern: PRML.blrKernel(Q, .5, .3).toFixed(9), ev: PRML.blrEvidence(G, 3, 5e-3, 11.1).lnEv.toFixed(9), alpha: Math.log(C.alpha).toFixed(9) }; });
  assert.deepStrictEqual(blrNums, { post: '-0.387224421,0.527133974', pred: '0.052615212', kern: '-0.054874348', ev: '-17.353758265', alpha: '1.057979468' }, 'Bayesian regression numbers in Chromium');
  const infoNums = await page.evaluate(() => { const p = PRML.infoFlat(PRML.INFO_Q, Math.E), B = PRML.infoBestQ(), K = PRML.infoKL(0, 1); return { h: PRML.infoH(p).toFixed(12), mult: PRML.infoMult(PRML.infoFlat(PRML.INFO_B30, 1), 1000).toFixed(12), bin: PRML.infoBinned(1, .1).H.toFixed(12), kl: [K.pq, K.qp].map(v => v.toFixed(12)).join(), best: [B.qp.mu, B.qp.s].map(v => v.toFixed(9)).join() }; });
  assert.deepStrictEqual(infoNums, { h: '1.953089571909', mult: '2.080241698404', bin: '3.721940114032', kl: '1.498919499952,2.135550418526', best: '1.997078298,0.604856426' }, 'information theory numbers in Chromium');
  const betaNums = await page.evaluate(() => { const D = PRML.betaDecomp(3.5, 1, 40), P = PRML.betaPost(2, 2, PRML.betaTosses(42, 30)); return { lg: PRML.betaLnGamma(4.2).toFixed(12), pdf: PRML.betaPdf(.3, 3.5, 1.5).toFixed(12), post: [P.A, P.B].join(), dec: [D.Ev, D.Vm].map(v => v.toExponential(10)).join(), dir: PRML.dirLnPdf([.2, .3, .5], [2, 3, 4]).toFixed(12), logit: PRML.betaLogitDens(.7, 2, 3).toFixed(12) }; });
  assert.deepStrictEqual(betaNums, { lg: '2.048555636961', pdf: '0.336079675674', post: '21,13', dec: '3.1778458745e-3,2.8247518884e-2', dir: '2.022871190191', logit: '0.195729124272' }, 'Beta and Dirichlet numbers in Chromium');
  const kdeNums = await page.evaluate(() => { const D = PRML.kdeData(42, 50), R = PRML.kdeRegion(.3, .0398, 50), Tr = PRML.knnData(42, 200); return { gauss: PRML.kdeGauss(D, .0398, .3).toFixed(12), loo: PRML.kdeLoo(D, .06).toFixed(12), ise: PRML.kdeIse(x => PRML.kdeGauss(D, .07, x)).toFixed(10), reg: [R.P, R.sd].map(v => v.toFixed(12)).join(), knn: [PRML.kdeKnn(D, 5, .5).toFixed(10), [1, 5, 15].map(K => PRML.knnClass(Tr, K, [.1, -.2])).join('')].join() }; });
  assert.deepStrictEqual(kdeNums, { gauss: '2.230021887021', loo: '0.230852262179', ise: '0.1656988395', reg: '0.089558606081,1.014639080809', knn: '0.5753420531,011' }, 'nonparametric density numbers in Chromium');
  const lcNums = await page.evaluate(() => { const D = PRML.lcLsData(42, 10), Fd = PRML.lcFiData(42), F = PRML.lcFisher(Fd), P = PRML.lcPerceptron(PRML.lcPcData(42), [0, 1, 0], 1000), L = PRML.lcLaplace(20); return { ls: PRML.lcLeastSq(D).map(v => v.toFixed(10)).join(), lr: PRML.lcLogistic(D).map(v => v.toFixed(8)).join(), fisher: F.w.map(v => v.toFixed(10)).join(), pc: P.hist[P.hist.length - 1].w.map(v => v.toFixed(10)).join(), lap: [L.z0, L.A, L.Z].map(v => v.toFixed(10)).join() }; });
  assert.deepStrictEqual(lcNums, { ls: '-0.0925820774,0.1111671948,-0.4949190949', lr: '-1.94636244,6.15879370,-7.92964430', fisher: '0.2622308273,-0.2541325121', pc: '0.0000000000,-1.8331497287,2.3497298401', lap: '0.0774795810,2.5435885342,1.4511893676' }, 'linear discriminant and Laplace numbers in Chromium');
  const rvmNums = await page.evaluate(() => { const D = PRML.rvmData(42), F = PRML.rvmFit(D, .15), L = F.last, p = PRML.rvmPredict(D, .15, L, .4), g = PRML.rvmGp(D, .15, L.beta, [.4])[0], T = PRML.rvmTwo(60, .5); return { fit: [L.beta, L.lnEv].map(v => v.toFixed(8)).join() + '/' + (F.hist.length - 1), pred: [p.mu, p.v, g.mu, g.v].map(v => v.toFixed(8)).join(), two: [T.lnC, T.aOpt].map(v => v.toFixed(10)).join(), lam: PRML.rvmLambda(.7, 3, 1.2).toFixed(12) }; });
  assert.deepStrictEqual(rvmNums, { fit: '20.48289544,-3.06254567/937', pred: '0.54942521,0.05316896,0.59933462,0.07265033', two: '-2.6469926689,1.7633100391', lam: '0.290209269155' }, 'RVM numbers in Chromium');
  const spNums = await page.evaluate(() => { const y = PRML.spData(42), C = PRML.spChain(y, 1.5, [3, 3]), V = PRML.spViterbi(y, 3), t = PRML.spTree(); return { chain: [C.Z, ...C.marg[4]].map(v => v.toFixed(10)).join(), vit: V.path.join('') + '/' + V.lmax.toFixed(10), tree: t.Z + '/' + t.marg[0][1].toFixed(12) }; });
  assert.deepStrictEqual(spNums, { chain: '99.3043061962,0.0018826322,0.0491955413,0.9489218265', vit: '22222221/11.9112820360', tree: '96/0.510416666667' }, 'sum-product numbers in Chromium');
  const hmcNums = await page.evaluate(() => { const S = PRML.hmcSliceChain(42, 1, 50), H = PRML.hmc1d(42, .2, 20, 50), R = PRML.hmc2d(42, .2, 20, .15, 50), I = PRML.hmcIntegrators(.3, 20); return { slice: S.zs.slice(-3).map(v => v.toFixed(10)).join(), hmc: [H.acc, ...H.zs.slice(-2)].map(v => v.toFixed(10)).join(), g2: [R.acc, ...R.hz[50]].map(v => v.toFixed(10)).join(), lf: I.H(I.lf[20]).toFixed(12), ch: PRML.hmcChainRuns(42, 3, 10, 1000, 1)[0].toFixed(10) }; });
  assert.deepStrictEqual(hmcNums, { slice: '-1.8616842886,-1.7360448791,-0.7767086274', hmc: '0.9800000000,-1.1256990669,-1.0205430454', g2: '0.8600000000,-0.6431431596,-0.7993245098', lf: '0.500763231877', ch: '-0.9846340657' }, 'HMC numbers in Chromium');
  const ppNums = await page.evaluate(() => { const X = PRML.ppData(42, .4).map(d => d.x), M = PRML.ppML(X), F = PRML.kpFit(PRML.kpData(42), .1, 3); return { ml: [M.l1, M.l2, ...M.W, PRML.ppLogLik(X, M.W, M.s2)].map(v => v.toFixed(10)).join(), kp: [F.lam[0], F.lam[2], PRML.kpProj(F, [.1, .2], 0)].map(v => v.toFixed(10)).join() }; });
  assert.deepStrictEqual(ppNums, { ml: '2.1519124639,0.1407388086,1.2385105456,0.6908438925,-134.4378471007', kp: '0.2319672681,0.0473780220,0.0168169430' }, 'PPCA numbers in Chromium');
  const hmmNums = await page.evaluate(() => { const P = PRML.hmmModel(.8, .7), X = PRML.hmmData(42, .8, .7, 60).x, F = PRML.hmmFB(X, P), V = PRML.hmmViterbi(X, P), X2 = PRML.hmmData(42, .8, .7, 200).x, H = PRML.hmmEM(X2, PRML.hmmInit(X2), 10); return { fb: [F.lnp, ...F.g[12]].map(v => v.toFixed(10)).join(), vit: V.path.join('') + '/' + V.lmax.toFixed(10), em: [H[10].lnp, ...H[10].P.mu].map(v => v.toFixed(10)).join() }; });
  assert.deepStrictEqual(hmmNums, { fb: '-81.8946369239,0.2375251488,0.7621128059,0.0003620453', vit: '111111111100122111110000000000001111110000000011111110000011/-89.1257650945', em: '-266.0066642556,0.0758346934,1.7139834490,3.0027223457' }, 'HMM numbers in Chromium');
  const pgmNums = await page.evaluate(() => { const b = PRML.defaults.pgm, d = PRML.pgmDenoise(b, 42), c = PRML.pgmChain(2); return { fuel: [PRML.pgmFuel(b, { g: 0 }), PRML.pgmFuel(b, { g: 0, b: 0 })].map(v => v.toFixed(6)).join(), icm: [d.errY, d.errX, d.eX].map(v => v.toFixed(6)).join(), chain: c.marg[3].map(v => v.toFixed(6)).join() }; });
  assert.deepStrictEqual(pgmNums, { fuel: '0.257143,0.111111', icm: '0.093099,0.039714,-5319.200000', chain: '0.457815,0.192345,0.349840' }, 'graphical-model numbers in Chromium');
  // Kalman lesson numbers recomputed in Chromium (data rounded to 1e-9; the filter is arithmetic only).
  const kfNums = await page.evaluate(() => { const b = PRML.defaults.kalman, r = PRML.kfRun(b, 42), t = PRML.kfTuneCurve(b, 42); return { raw: [r.data.z[39], r.rawRms, r.filtRms].map(v => v.toFixed(4)).join(), k10: [r.rows[9].K, r.rows[9].mu, r.rows[9].V].map(v => v.toFixed(4)).join(), tune: [t[0].rms, t[40].rms, t[80].rms].map(v => v.toFixed(4)).join() }; });
  assert.deepStrictEqual(kfNums, { raw: '-4.1313,2.9883,1.5877', k10: '0.2832,2.2719,2.5489', tune: '2.7011,1.5877,2.7612' }, 'Kalman numbers in Chromium');
  // Equal-scale Gaussian chart: both axes share one tick spacing, and the y axis shows a usable scale.
  for (const [vw, step] of [[1440, 0], [1440, 3], [390, 0], [390, 3]]) {
    await page.setViewportSize({ width: vw, height: vw > 500 ? 900 : 844 });
    const ticks = await page.evaluate(s => {
      PRML.selectStep('gaussian', s); PRML.setupExperiment();
      const all = [...document.querySelectorAll('#chart .tick-label')].map(t => ({ a: t.getAttribute('text-anchor'), v: +t.textContent }));
      return { x: all.filter(t => t.a === 'middle').map(t => t.v), y: all.filter(t => t.a === 'end').map(t => t.v) };
    }, step);
    assert(ticks.y.length >= 3, `${vw}px gaussian step ${step + 1}: y axis needs at least 3 ticks, got ${ticks.y}`);
    assert.strictEqual(ticks.x[1] - ticks.x[0], ticks.y[1] - ticks.y[0], `${vw}px gaussian step ${step + 1}: x/y tick spacing must match`);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  // Choosing an answer, then moving a slider with the keyboard, keeps step and answer.
  await page.evaluate(() => PRML.selectStep('gaussian', 2));
  await page.click('#quiz-tab');
  await page.locator('input[name="quiz-answer"]').nth(1).check();
  const before = await page.evaluate(() => ({ step: PRML.state.module + PRML.state.step, rho: PRML.state.params.gaussian.rho }));
  await page.locator('#basic-controls input[type=range]').last().focus();
  await page.keyboard.press('ArrowLeft');
  const after = await page.evaluate(() => ({ step: PRML.state.module + PRML.state.step, rho: PRML.state.params.gaussian.rho, checked: document.querySelector('input[name="quiz-answer"]:checked')?.value }));
  assert.strictEqual(after.step, before.step, 'keyboard slider change must not navigate');
  assert.notStrictEqual(after.rho, before.rho, 'keyboard slider change must update the parameter');
  assert.strictEqual(after.checked, '1', 'keyboard slider change must keep the selected answer');
  // Tab key reaches the theme toggle from the top of the page.
  await page.goto(url);
  let reached = false;
  for (let i = 0; i < 6 && !reached; i++) { await page.keyboard.press('Tab'); reached = await page.evaluate(() => document.activeElement?.id === 'theme'); }
  assert(reached, 'theme toggle reachable with Tab');
  // ---- Usability pass (2026-11-11).
  // Visible text never shows raw TeX (a backslash or a dollar sign outside rendered math), and slider labels carry no step notes.
  const rawText = await page.evaluate(() => {
    const bad = [], visible = el => { const c = el.cloneNode(true); c.querySelectorAll('.katex').forEach(k => k.remove()); return c.textContent; };
    const words = /(?<![\\a-zA-Z])(sigma|epsilon|alpha|beta|gamma|lambda|theta|rho|tau|mathbf|mathrm|boldsymbol|frac|sqrt)(?![a-zA-Z])/;
    for (const m of Object.keys(PRML.topics)) for (let st = 0; st < 5; st++) {
      PRML.state.aidOpen = true; PRML.selectStep(m, st); PRML.setupExperiment();
      for (const id of ['readouts', 'legend', 'learn-pane', 'quiz-pane', 'basic-controls', 'advanced-controls', 'presets', 'navigation']) { const t = visible(document.getElementById(id)); if (/\\|\$/.test(t)) bad.push(`${m} ${st + 1} #${id}: ${(t.match(/.{0,20}[\\$].{0,20}/) || [''])[0]}`); }
      for (const a of document.querySelectorAll('.controls annotation, #readouts annotation, #legend annotation')) if (words.test(a.textContent)) bad.push(`${m} ${st + 1}: TeX command typed without backslash: ${a.textContent.slice(0, 40)}`);
      const shown = [...document.querySelectorAll('.controls input[type=range]')].map(e => e.dataset.param), keep = PRML.stepKeys(m, st);
      if (shown.join() !== PRML.controlSpecs[m].map(c => c[0]).filter(k => keep.includes(k)).join()) bad.push(`${m} ${st + 1}: sliders shown ${shown} differ from STEP_CONTROLS ${keep}`);
      if (/步）/.test(document.querySelector('.controls').textContent)) bad.push(`${m} ${st + 1}: slider label still carries a step note`);
      if (document.getElementById('advanced').hidden !== !document.querySelector('#advanced-controls input')) bad.push(`${m} ${st + 1}: "more parameters" visibility is wrong`);
      if (!shown.length && !document.querySelector('.no-controls')) bad.push(`${m} ${st + 1}: no sliders and no note`);
      // Source references are footnotes: none left inline, and every superscript has its entry.
      const prose = [...document.querySelectorAll('.lesson-prose, .lesson-example')].map(e => e.textContent).join(' ');
      if (/笔记 ?\d+-\d+|笔记第 ?\d+/.test(prose)) bad.push(`${m} ${st + 1}: inline source reference left in the text`);
      const sups = document.querySelectorAll('.lesson-prose sup.cite, .lesson-example sup.cite').length, items = document.querySelectorAll('.lesson-cites li').length;
      if ((sups > 0) !== (items > 0) || items > sups) bad.push(`${m} ${st + 1}: ${sups} reference marks but ${items} footnotes`);
    }
    PRML.state.aidOpen = false; return bad;
  });
  for (const t of rawText) failures.push('text: ' + t);
  // The fast bandwidth curves of the density module equal the direct computation bit for bit, whatever the order of sample sizes.
  assert(await page.evaluate(() => [700, 710, 690, 300, 1000, 10, 640, 50].every(n => { const a = PRML.kdeCurves(42, n), b = PRML.kdeCurvesDirect(42, n); return a.every((q, i) => Object.is(q.ise, b[i].ise) && Object.is(q.loo, b[i].loo)); })), 'incremental KDE curves equal the direct ones');
  // Beginner aids: only the one-sentence gist is open at first; the reader's choice to unfold is remembered.
  await page.evaluate(() => PRML.selectStep('vi', 0));
  assert.strictEqual(await page.$eval('#aid-more', e => e.open), false, 'aid details start folded');
  assert(await page.isVisible('.aid-gist'), 'gist stays visible');
  await page.click('#aid-more > summary');
  await page.waitForFunction(() => PRML.state.aidOpen);
  await page.evaluate(() => PRML.selectStep('vi', 2));
  assert.strictEqual(await page.$eval('#aid-more', e => e.open), true, 'aid details stay unfolded on the next step');
  await page.click('#aid-more > summary');
  await page.waitForFunction(() => !PRML.state.aidOpen);
  // Contents: hidden behind the top-bar button; the chart panel starts at the left edge; the list floats over the page.
  await page.evaluate(() => PRML.selectStep('gp', 0));
  assert(!(await page.isVisible('#navigation')), 'contents start closed');
  const layoutLeft = await page.evaluate(() => [document.querySelector('.layout'), document.querySelector('.experiment')].map(e => Math.round(e.getBoundingClientRect().left)));
  assert(Math.abs(layoutLeft[0] - layoutLeft[1]) <= 1, 'no contents column next to the chart');
  const openNav = async () => { if (!(await page.isVisible('#navigation'))) await page.click('#nav-toggle'); };
  const expBefore = await page.evaluate(() => document.querySelector('.experiment').getBoundingClientRect().width);
  await openNav();
  assert.strictEqual(await page.evaluate(() => document.querySelector('.experiment').getBoundingClientRect().width), expBefore, 'opening the contents does not reflow the page');
  assert.strictEqual(await page.getAttribute('#nav-toggle', 'aria-expanded'), 'true');
  await page.mouse.click(1400, 880);
  assert(!(await page.isVisible('#navigation')), 'a click outside closes the contents');
  await openNav(); await page.keyboard.press('Escape');
  assert(!(await page.isVisible('#navigation')), 'Escape closes the contents');
  assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'nav-toggle', 'focus returns to the contents button');
  await openNav(); await page.click('.step[data-step="2"]');
  assert.strictEqual(await page.evaluate(() => PRML.state.module + PRML.state.step), 'gp2', 'choosing a step in the contents opens it');
  assert(!(await page.isVisible('#navigation')), 'choosing a step closes the contents');
  assert((await page.textContent('#nav-toggle')).includes('第 3 / 5 步'), 'the contents button names the step');
  // Grouped; only the group of the open topic is expanded; other groups open on demand; prerequisite links work.
  await openNav();
  assert.deepStrictEqual(await page.$$eval('.nav-group.open .group-head span', e => e.map(x => x.textContent)), ['核方法']);
  assert.strictEqual(await page.$$eval('.topic', e => e.length), 28, 'all topics are in the contents');
  await page.click('.group-head[data-group="0"]');
  assert(await page.isVisible('.topic[data-module="bayes"]'), 'a collapsed group opens on click (and the contents stay open)');
  // The group of the open topic can be collapsed too, and stays collapsed while moving between its steps.
  await page.click('.group-head[data-group="2"]');
  assert(!(await page.isVisible('.topic[data-module="gp"]')), 'the group of the open topic collapses on click');
  await page.click('#next'); await openNav();
  assert(!(await page.isVisible('.topic[data-module="gp"]')), 'a collapsed group stays collapsed on the next step');
  await page.click('.group-head[data-group="2"]');
  assert(await page.isVisible('.topic[data-module="gp"]'), 'and opens again on a second click');
  await page.click('.group-head[data-group="2"]');
  await page.evaluate(() => PRML.selectStep('svm', 0)); await openNav();
  assert(await page.isVisible('.topic[data-module="svm"]'), 'choosing another topic opens its group again');
  await page.click('.group-head[data-group="0"]');
  assert(!(await page.isVisible('.topic[data-module="bayes"]')), 'an opened group closes on a second click');
  await page.click('.group-head[data-group="0"]');
  await page.evaluate(() => PRML.selectStep('gp', 0)); await openNav();
  await page.click('.pre-link[data-module="blr"]');
  assert.strictEqual(await page.evaluate(() => PRML.state.module + PRML.state.step), 'blr0', 'prerequisite link opens that topic');
  // Every step has its own address; the last position is remembered; an address in the URL wins.
  assert.strictEqual(await page.evaluate(() => { PRML.selectStep('svm', 3); return location.hash; }), '#svm/4');
  await page.goto(url);
  assert.strictEqual(await page.evaluate(() => PRML.state.module + PRML.state.step), 'svm3', 'last position restored');
  await page.goto(url + '#hmm/2'); await page.reload();
  assert.strictEqual(await page.evaluate(() => PRML.state.module + PRML.state.step), 'hmm1', 'address in the URL wins');
  await page.evaluate(() => { location.hash = '#rl/5'; });
  await page.waitForFunction(() => PRML.state.module === 'rl' && PRML.state.step === 4);
  await page.goto(url + '#nonsense/9'); await page.reload();
  assert.strictEqual(await page.evaluate(() => PRML.state.module), 'rl', 'an invalid address falls back to the remembered position');
  // Phone: the contents are a drawer whose entries do not overlap; choosing a topic closes it.
  const phone = await browser.newPage({ viewport: { width: 390, height: 844 } });
  await phone.goto(url);
  assert(!(await phone.isVisible('#navigation')), 'phone contents start closed');
  await phone.click('#nav-toggle');
  await phone.click('.group-head[data-group="3"]');
  const overlaps = await phone.evaluate(() => { const r = [...document.querySelectorAll('#navigation button')].filter(e => e.offsetParent).map(e => e.getBoundingClientRect()); let n = 0; for (let i = 0; i < r.length; i++) for (let j = i + 1; j < r.length; j++) if (Math.min(r[i].right, r[j].right) - Math.max(r[i].left, r[j].left) > 1 && Math.min(r[i].bottom, r[j].bottom) - Math.max(r[i].top, r[j].top) > 1) n++; return n; });
  assert.strictEqual(overlaps, 0, 'phone contents entries do not overlap');
  await phone.click('.topic[data-module="gmm"]');
  assert.strictEqual(await phone.evaluate(() => PRML.state.module), 'gmm', 'phone topic tap opens that topic');
  assert(!(await phone.isVisible('#navigation')), 'phone contents close after choosing');
  assert((await phone.textContent('#nav-toggle')).includes('高斯混合'), 'phone contents button names the open topic');
  // Phone: legend and numbers below the chart never overlap, in any step.
  const stacked = await phone.evaluate(() => { const bad = []; for (const m of Object.keys(PRML.topics)) for (let st = 0; st < 5; st++) { PRML.selectStep(m, st); const a = document.getElementById('legend').getBoundingClientRect(), b = document.getElementById('readouts').getBoundingClientRect(), c = document.querySelector('.controls').getBoundingClientRect(); if (a.bottom > b.top + 1 || b.bottom > c.top + 1) bad.push(m + (st + 1)); } return bad; });
  assert.deepStrictEqual(stacked, [], 'phone: legend, readouts and sliders are stacked without overlap');
  // Phone: while the explanation is read, a copy of the chart stays on top; it can be folded and leads back to the full chart.
  await phone.evaluate(() => { PRML.selectStep('vi', 3); document.querySelector('.lesson-example').scrollIntoView(); });
  await phone.waitForSelector('#mini-chart:not([hidden])');
  assert(await phone.$eval('#mini-svg', e => e.querySelectorAll('path, polyline, line, circle').length > 3 && e.getBoundingClientRect().height > 150), 'small chart shows the plot');
  await phone.click('[data-aid="tour-start"]', { timeout: 1000 }).catch(() => {});
  await phone.click('#mini-fold');
  assert(!(await phone.isVisible('#mini-svg')), 'small chart folds');
  await phone.click('#mini-fold');
  await phone.click('#mini-back');
  await phone.waitForSelector('#mini-chart', { state: 'hidden' });
  await phone.evaluate(() => window.scrollTo(0, 0));
  await phone.close();
  const desk = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await desk.goto(url);
  assert.strictEqual(await desk.evaluate(() => { PRML.selectStep('vi', 3); document.querySelector('.learning-scroll').scrollTop = 600; dispatchEvent(new Event('scroll')); return new Promise(r => requestAnimationFrame(() => r(document.getElementById('mini-chart').hidden))); }), true, 'no small chart on wide screens');
  // ---- Code tab (2026-11-12, sample topic: gaussian). The tab exists only for topics with code; the current step's section is highlighted.
  await desk.evaluate(() => PRML.selectStep('gaussian', 2));
  assert(await desk.isVisible('#code-tab'), 'code tab on a topic with code');
  await desk.click('#code-tab');
  assert(await desk.isVisible('#code-view') && !(await desk.isVisible('#plot-view')), 'code tab shows the code');
  assert.strictEqual(await desk.$eval('.code-sec.now', e => e.textContent.slice(0, 7)), '# 第 3 步', 'the section of the current step is highlighted');
  await desk.click('#next');
  assert.strictEqual(await desk.$eval('.code-sec.now', e => e.textContent.slice(0, 7)), '# 第 4 步', 'the highlight follows the step');
  await desk.evaluate(() => { const i = document.querySelector('#basic-controls input'); i.value = i.min; i.dispatchEvent(new Event('input', { bubbles: true })); });
  assert((await desk.textContent('#code-view')).includes(await desk.evaluate(() => PRML.pyNum(PRML.state.params.gaussian.sx))), 'code follows the sliders');
  await desk.focus('#code-tab'); await desk.keyboard.press('ArrowRight');
  assert.strictEqual(await desk.evaluate(() => PRML.state.view), 'chart', 'arrow keys cycle through the three tabs');
  await desk.keyboard.press('ArrowLeft');
  assert.strictEqual(await desk.evaluate(() => PRML.state.view), 'code');
  // Since 2026-11-12 every topic has code, so the code view stays open when the topic changes.
  assert.deepStrictEqual(await desk.evaluate(() => Object.keys(PRML.topics).filter(k => !PRML.CODES[k])), [], 'every topic has a program');
  await desk.evaluate(() => PRML.selectStep('bayes', 0));
  assert(await desk.isVisible('#code-tab') && await desk.isVisible('#code-view'), 'the code view stays open on another topic');
  // Every topic's program: "= ..." comments are checked exactly against Python's output, "接近 ..." ones against CODE_NEAR bounds.
  // Gaussian also compares its exact numbers with the page readouts.
  const codeCases = await desk.evaluate(() => {
    const P = PRML, out = [];
    for (const m of Object.keys(P.CODES)) {
      const specs = P.controlSpecs[m]; let x = 20261112 + m.length;
      const rnd = () => { x = (x * 1103515245 + 12345) % 2147483648; return x / 2147483648; };
      const grid = (sp, f) => +(sp[2] + Math.round(f * Math.round((sp[3] - sp[2]) / sp[4])) * sp[4]).toFixed(10);
      const cfgs = [{}, ...(P.presetBank[m] || []).map(q => q[1]), ...[0, 1].map(f => Object.fromEntries(specs.map(sp => [sp[0], grid(sp, f)])))];
      for (let i = 0; i < (m === 'gaussian' ? 6 : 3); i++) cfgs.push(Object.fromEntries(specs.map(sp => [sp[0], grid(sp, rnd())])));
      for (const c of cfgs) {
        P.state.params[m] = { ...P.defaults[m], ...c };
        const read = st => { P.selectStep(m, st); return [...document.querySelectorAll('#readouts .readout strong annotation')].map(e => e.textContent).join(' '); };
        const p = { ...P.state.params[m] };
        out.push({ m, p, code: P.codeText(m, p), near: P.CODE_NEAR[m] ? P.CODE_NEAR[m](p) : [], r2: m === 'gaussian' ? read(2) : '', r3: m === 'gaussian' ? read(3) : '' });
      }
      P.state.params[m] = { ...P.defaults[m] };
    }
    return out;
  });
  const nums = t => (String(t).match(/-?\d+\.\d+(?:e[-+]?\d+)?|-?\d+(?:e[-+]?\d+)?/g) || []).map(Number);
  // The page rounds ties up (0.5625 -> 0.563) and NumPy to even (0.562), so code comments and page readouts may differ by one in the last digit.
  const near = (a, b) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= 0.0011);
  let python = null;
  try { require('node:child_process').execFileSync('python3', ['-I', '-c', 'import numpy'], { stdio: 'ignore' }); python = true; } catch { python = false; }
  for (const c of codeCases) {
    const where = `${c.m} ${JSON.stringify(c.p)}`;
    const prints = c.code.split('\n').filter(l => /^\s*print\(/.test(l)).map(l => { const i = l.indexOf('#'); assert(i > 0, `print without comment: ${l} (${where})`); return l.slice(i + 1).trim(); });
    prints.forEach(t => assert(t.startsWith('=') || t.startsWith('接近'), `comment must start with "=" or "接近": ${t} (${where})`));
    assert.strictEqual(prints.filter(t => t.startsWith('接近')).length, c.near.length, `one CODE_NEAR entry per "接近" print (${where})`);
    if (c.m === 'gaussian') {
      const exact = prints.filter(t => t.startsWith('='));
      const pairs = t => [...String(t).matchAll(/\((-?[\d.]+),\s*(-?[\d.]+)\)/g)].flatMap(m => [+m[1], +m[2]]);
      assert(near([nums(exact[1].split('；')[0])[1]], [+c.r2.match(/=(-?\d+\.\d+)/)[1]]), `code covariance equals the page (${where}): ${exact[1]} vs ${c.r2}`);
      assert(near(pairs(exact[2] + ' ' + exact[3]), pairs(c.r3)) && pairs(c.r3).length === 4, `code eigen numbers equal the page (${where}): ${exact[2]} ${exact[3]} vs ${c.r3}`);
    }
    if (!python) continue;
    let run;
    try { run = require('node:child_process').execFileSync('python3', ['-I', '-c', 'import builtins\n_p = builtins.print\ndef print(*a, **k):\n    _p(*a, **k); _p("@@")\n' + c.code], { stdio: ['ignore', 'pipe', 'pipe'] }).toString().split('@@\n').slice(0, -1); }
    catch (e) { assert.fail(`python failed for ${where}: ${String(e.stderr).slice(-600)}`); }
    assert.strictEqual(run.length, prints.length, `every print ran (${where})`);
    let k = 0;
    prints.forEach((t, i) => {
      const got = nums(run[i]);
      if (t.startsWith('=')) { const want = nums(t.slice(1).split(/[；：，]/)[0]); assert(JSON.stringify(got) === JSON.stringify(want), `${where}: python prints ${run[i].trim()} for "${t}"`); return; }
      let b = c.near[k++];
      if (typeof b[0] === 'string') { if (run[i].trim() === b[0]) return; b = b.slice(1); } // a word such as 发散 the output may be instead, for some random numbers
      assert(got.length > 0, `${where}: "${t}" printed no number`);
      got.forEach((v, j) => { const [lo, hi] = b[Math.min(j, b.length - 1)]; assert(v >= lo && v <= hi, `${where}: ${run[i].trim()} outside [${lo}, ${hi}] for "${t}"`); });
    });
  }
  codeChecks = `${new Set(codeCases.map(c => c.m)).size} topics, ${codeCases.length} settings` + (python ? ' (python ran)' : ' (python not available)');
  await desk.close();
  await browser.close();

  if (networkRequests) failures.push(`${networkRequests} network requests attempted`);
  if (failures.length) { console.error(failures.join('\n')); console.error(`FAIL: ${failures.length} problems`); process.exit(1); }
  console.log(JSON.stringify({ status: 'PASS', browser: 'chromium', pages, stepChecks, derivationChecks, aidChecks, codeChecks, networkRequests, viewports: viewports.map(v => v.join('x')), schemes: ['light', 'dark'] }));
})().catch(e => { console.error(e); process.exit(1); });
