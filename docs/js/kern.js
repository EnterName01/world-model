/* kern.js – gemeinsamer Code für Seite und Web Worker.
   Klassisches Skript (kein Modul), damit es auch per importScripts im Worker läuft.
   Alles hängt an self.WM. */
(function (g) {
  'use strict';
  const WM = (g.WM = g.WM || {});

  /* ---------- Zufall (mit Startwert, damit Läufe reproduzierbar sind) ---------- */
  WM.rng = function (seed) {
    let s = seed >>> 0 || 1;
    const next = () => {
      s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
      return s / 4294967296;
    };
    let spare = null;
    next.normal = () => {
      if (spare !== null) { const v = spare; spare = null; return v; }
      let u = 0, v = 0;
      while (u === 0) u = next();
      v = next();
      const r = Math.sqrt(-2 * Math.log(u));
      spare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    };
    return next;
  };

  /* ---------- MDN: aus Mischung ein z ziehen, mit Temperatur τ ----------
     Wie bei Ha & Schmidhuber: jede Dimension von z hat ihre eigene Mischung aus K Normalverteilungen.
     τ teilt die Logits der Mischungsgewichte und skaliert σ mit √τ. */
  WM.mdnSample = function (logpi, mu, logsigma, Z, K, tau, rng, b = 0) {
    const z = new Float32Array(Z);
    const off = b * Z * K;
    const sq = Math.sqrt(tau);
    for (let d = 0; d < Z; d++) {
      const o = off + d * K;
      let max = -Infinity;
      for (let k = 0; k < K; k++) max = Math.max(max, logpi[o + k] / tau);
      let sum = 0;
      const w = new Array(K);
      for (let k = 0; k < K; k++) { w[k] = Math.exp(logpi[o + k] / tau - max); sum += w[k]; }
      let r = rng() * sum, k = 0;
      while (k < K - 1 && r > w[k]) { r -= w[k]; k++; }
      z[d] = mu[o + k] + Math.exp(logsigma[o + k]) * sq * rng.normal();
    }
    return z;
  };

  WM.sigmoid = (x) => 1 / (1 + Math.exp(-x));

  /* ---------- C: lineare Schicht wie im Paper ----------
     Eingabe [z, h, c], ein Ausgang in [-1, 1], in Drittel geteilt: links, stehen, rechts. */
  WM.controllerSize = (Z, H) => Z + 2 * H + 1;
  WM.act = function (params, z, h, c, Z, H) {
    let s = params[Z + 2 * H];
    for (let i = 0; i < Z; i++) s += params[i] * z[i];
    for (let i = 0; i < H; i++) s += params[Z + i] * h[i] + params[Z + H + i] * c[i];
    const y = Math.tanh(s);
    return y < -1 / 3 ? -1 : y > 1 / 3 ? 1 : 0;
  };

  /* ---------- Backends ----------
     Beide bieten dieselbe Schnittstelle:
       encode(v, bilder, N)   bilder: Float32Array N×3×64×64 (0–1)  → μ: Float32Array N×Zv
       decode(v, z, N)        → Float32Array N×3×64×64
       mStep(z, a, h, c, B)   → { logpi, mu, logsigma (B×Z×K), done (B, Logit), h, c (B×H) }
     v ist 'v32' oder 'v4'. */

  /* Demo-Backend: lineare Platzhalter-Modelle (PCA + lineares M), nur zum Testen der Seite. */
  WM.DemoBackend = async function (meta, basis) {
    const P = meta.bild * meta.bild * 3;
    const ladeV = async (url, Zv) => {
      const buf = new Float32Array(await (await fetch(basis + url)).arrayBuffer());
      return { Z: Zv, mean: buf.subarray(0, P), comp: buf.subarray(P, P + Zv * P), scale: buf.subarray(P + Zv * P) };
    };
    const V = { v32: await ladeV(meta.demo.v32, meta.z), v4: await ladeV(meta.demo.v4, meta.z_klein) };
    const M = await (await fetch(basis + meta.demo.m)).json();
    const Z = M.z, K = M.k;
    return {
      art: 'demo', Z, K, H: 0,
      async encode(v, x, N) {
        const m = V[v], out = new Float32Array(N * m.Z);
        for (let n = 0; n < N; n++) for (let j = 0; j < m.Z; j++) {
          let s = 0; const cj = j * P, xn = n * P;
          for (let p = 0; p < P; p++) s += (x[xn + p] - m.mean[p]) * m.comp[cj + p];
          out[n * m.Z + j] = s / m.scale[j];
        }
        return out;
      },
      async decode(v, z, N) {
        const m = V[v], out = new Float32Array(N * P);
        for (let n = 0; n < N; n++) {
          const o = n * P; out.set(m.mean, o);
          for (let j = 0; j < m.Z; j++) {
            const w = z[n * m.Z + j] * m.scale[j], cj = j * P;
            for (let p = 0; p < P; p++) out[o + p] += w * m.comp[cj + p];
          }
          for (let p = 0; p < P; p++) out[o + p] = Math.min(1, Math.max(0, out[o + p]));
        }
        return out;
      },
      async mStep(z, a, h, c, B) {
        const logpi = new Float32Array(B * Z * K), mu = new Float32Array(B * Z * K),
          logsigma = new Float32Array(B * Z * K), done = new Float32Array(B);
        for (let b = 0; b < B; b++) {
          const f = new Float32Array(Z + 2);
          for (let i = 0; i < Z; i++) f[i] = z[b * Z + i];
          f[Z] = a[b]; f[Z + 1] = 1;
          let dl = 0;
          for (let i = 0; i < Z + 2; i++) dl += M.done_w[i] * f[i];
          done[b] = dl;
          for (let d = 0; d < Z; d++) {
            let pred = 0; const w = M.W[d];
            for (let i = 0; i < Z + 2; i++) pred += w[i] * f[i];
            for (let k = 0; k < K; k++) {
              const o = b * Z * K + d * K + k;
              logpi[o] = M.logpi[k]; mu[o] = pred + M.offsets[d][k]; logsigma[o] = M.logsigma[d][k];
            }
          }
        }
        return { logpi, mu, logsigma, done, h: new Float32Array(0), c: new Float32Array(0) };
      }
    };
  };

  /* ONNX-Backend: die echten, mit VizDoom trainierten Modelle. Braucht ONNX Runtime Web (global ort). */
  WM.OnnxBackend = async function (meta, basis) {
    const ort = g.ort;
    ort.env.wasm.numThreads = 1;
    if (WM.ortPfad) ort.env.wasm.wasmPaths = WM.ortPfad;
    const opt = { executionProviders: ['wasm'] };
    const s = {};
    for (const key of Object.keys(meta.onnx)) s[key] = await ort.InferenceSession.create(basis + meta.onnx[key], opt);
    const Z = meta.z, K = meta.k, H = meta.h, S = meta.bild;
    const T = (data, dims) => new ort.Tensor('float32', data, dims);
    return {
      art: 'onnx', Z, K, H,
      async encode(v, x, N) {
        const r = await s[v + '_encoder'].run({ bild: T(x, [N, 3, S, S]) });
        return r.mu.data;
      },
      async decode(v, z, N) {
        const Zv = v === 'v4' ? meta.z_klein : Z;
        const r = await s[v + '_decoder'].run({ z: T(z, [N, Zv]) });
        return r.bild.data;
      },
      async mStep(z, a, h, c, B) {
        const r = await s.m.run({ z: T(z, [B, Z]), a: T(a, [B, 1]), h: T(h, [B, H]), c: T(c, [B, H]) });
        return { logpi: r.logpi.data, mu: r.mu.data, logsigma: r.logsigma.data, done: r.done.data, h: r.h_neu.data, c: r.c_neu.data };
      }
    };
  };

  WM.ladeBackend = async function (meta, basis) {
    if (meta.backend === 'onnx') return WM.OnnxBackend(meta, basis);
    return WM.DemoBackend(meta, basis);
  };

  /* ---------- Ein Traum mit B parallelen Agenten ----------
     Gibt pro Agent zurück, wie viele Zeitschritte er überlebt hat. */
  WM.traeumeBatch = async function (be, startZ, paramsListe, tau, maxSchritte, rng) {
    const B = paramsListe.length, Z = be.Z, H = be.H;
    let z = new Float32Array(B * Z), h = new Float32Array(B * H), c = new Float32Array(B * H);
    for (let b = 0; b < B; b++) z.set(startZ[b % startZ.length], b * Z);
    const lebt = new Array(B).fill(true), schritte = new Array(B).fill(0);
    const a = new Float32Array(B);
    for (let t = 0; t < maxSchritte; t++) {
      for (let b = 0; b < B; b++) {
        a[b] = lebt[b] ? WM.act(paramsListe[b], z.subarray(b * Z, (b + 1) * Z), h.subarray(b * H, (b + 1) * H), c.subarray(b * H, (b + 1) * H), Z, H) : 0;
      }
      const r = await be.mStep(z, a, h, c, B);
      const zNeu = new Float32Array(B * Z);
      let noch = false;
      for (let b = 0; b < B; b++) {
        zNeu.set(WM.mdnSample(r.logpi, r.mu, r.logsigma, Z, be.K, tau, rng, b), b * Z);
        if (!lebt[b]) continue;
        schritte[b]++;
        if (rng() < WM.sigmoid(r.done[b])) lebt[b] = false; else noch = true;
      }
      z = zNeu; if (H) { h = new Float32Array(r.h); c = new Float32Array(r.c); }
      if (!noch) break;
    }
    return schritte;
  };
})(self);
