/* training-worker.js – trainiert C live im Traum von M.
   Läuft im Hintergrund (Web Worker), damit die Seite nicht einfriert.
   Verfahren: einfache Evolutionsstrategie (Ha & Schmidhuber nutzen CMA-ES; das Prinzip ist dasselbe:
   viele leicht veränderte Varianten von C ausprobieren, die besseren setzen sich durch). */
'use strict';
importScripts('kern.js');

let be = null;

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.cmd === 'init') {
      if (m.meta.backend === 'onnx') {
        importScripts(m.ortSkript);
        self.WM.ortPfad = m.ortPfad;
      }
      be = await self.WM.ladeBackend(m.meta, m.basis);
      self.postMessage({ typ: 'bereit' });
    } else if (m.cmd === 'train') {
      await trainiere(m);
    }
  } catch (err) {
    self.postMessage({ typ: 'fehler', text: String(err && err.message || err) });
  }
};

async function trainiere({ tau, startZ, cfg, seed }) {
  const WM = self.WM, rng = WM.rng(seed);
  const n = WM.controllerSize(be.Z, be.H);
  const theta = new Float32Array(n);                 // Startpunkt: C tut erst einmal nichts
  const halb = Math.floor(cfg.population / 2);
  const t0 = performance.now();
  for (let gen = 0; gen < cfg.generationen; gen++) {
    // Paare von Varianten: θ + σε und θ − σε
    const eps = [], kandidaten = [];
    for (let i = 0; i < halb; i++) {
      const e = new Float32Array(n);
      for (let j = 0; j < n; j++) e[j] = rng.normal();
      eps.push(e);
      const plus = new Float32Array(n), minus = new Float32Array(n);
      for (let j = 0; j < n; j++) { plus[j] = theta[j] + cfg.sigma * e[j]; minus[j] = theta[j] - cfg.sigma * e[j]; }
      kandidaten.push(plus, minus);
    }
    const fitness = await WM.traeumeBatch(be, startZ, kandidaten, tau, cfg.max_schritte, rng);
    // Ränge statt Rohwerte (stabiler)
    const idx = fitness.map((f, i) => [f, i]).sort((a, b) => a[0] - b[0]);
    const rang = new Float32Array(fitness.length);
    idx.forEach(([, i], r) => { rang[i] = r / (fitness.length - 1) - 0.5; });
    const grad = new Float32Array(n);
    for (let i = 0; i < halb; i++) {
      const d = rang[2 * i] - rang[2 * i + 1];
      for (let j = 0; j < n; j++) grad[j] += d * eps[i][j];
    }
    for (let j = 0; j < n; j++) theta[j] += (cfg.lernrate / (halb * cfg.sigma)) * grad[j];
    const mittel = fitness.reduce((s, f) => s + f, 0) / fitness.length;
    self.postMessage({ typ: 'runde', gen: gen + 1, von: cfg.generationen, mittel, best: Math.max(...fitness) });
  }
  self.postMessage({ typ: 'fertig', params: theta, sekunden: (performance.now() - t0) / 1000 }, [theta.buffer]);
}
