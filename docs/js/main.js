/* main.js – verbindet die Seite mit den Modellen. */
(async function () {
  'use strict';
  const WM = window.WM;
  const $ = (id) => document.getElementById(id);
  const basis = new URL('.', location.href).href;
  const status = (t, fehler) => { const s = $('status'); s.textContent = t; s.classList.toggle('fehler', !!fehler); };
  const komma = (x, n = 2) => x.toFixed(n).replace('.', ',');
  const pause = (ms) => new Promise((r) => setTimeout(r, ms));
  /* Bricht beim Start etwas ab, steht der Grund oben statt „Modelle werden geladen …“. */
  window.addEventListener('unhandledrejection', (e) => status('Fehler: ' + (e.reason && e.reason.message || e.reason), true));
  window.addEventListener('error', (e) => status('Fehler: ' + e.message, true));

  let meta, echt, be, worker;
  const S = 64, P = S * S * 3;

  /* ---------- Laden ---------- */
  try {
    meta = await (await fetch('data/meta.json')).json();
    echt = await (await fetch('data/echtes_spiel.json')).json();
    if (meta.backend === 'onnx') await ladeOrt();
    be = nacheinander(await WM.ladeBackend(meta, basis));
  } catch (e) {
    status('Die Modelle konnten nicht geladen werden: ' + e.message, true);
    return;
  }
  if (be.art === 'demo') { $('demo-hinweis').hidden = false; $('demo-hinweis').textContent = meta.hinweis_demo; }

  /* Läuft die Seite über start.py (Laptop oder Server)? Dann kann C im echten VizDoom getestet werden.
     Auf GitHub Pages gibt es api/status nicht, dann bleibt es beim vorab gemessenen Vergleichswert. */
  let lokal = null;
  try {
    const r = await fetch('api/status', { cache: 'no-store' });
    if (r.ok) { const j = await r.json(); if (j && j.vizdoom) lokal = j; }
  } catch (e) { /* kein start.py */ }

  /* Level 1, 2 und 3 benutzen dieselben Modelle. ONNX Runtime mag keine gleichzeitigen Aufrufe
     auf derselben Sitzung, deshalb kommen alle Aufrufe in eine Warteschlange. */
  function nacheinander(roh) {
    let kette = Promise.resolve();
    const reihe = (f) => (...args) => { const p = kette.then(() => f.apply(roh, args)); kette = p.catch(() => {}); return p; };
    return { ...roh, encode: reihe(roh.encode), decode: reihe(roh.decode), mStep: reihe(roh.mStep) };
  }

  async function ladeOrt() {
    const versuche = [meta.ort.lokal, meta.ort.cdn + 'ort.min.js'];
    for (const src of versuche) {
      try {
        await new Promise((ok, nein) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = nein; document.head.appendChild(s); });
        WM.ortPfad = src === meta.ort.lokal ? new URL('vendor/', basis).href : meta.ort.cdn;
        WM.ortSkript = new URL(src, basis).href;
        return;
      } catch (e) { /* nächste Quelle */ }
    }
    throw new Error('ONNX Runtime nicht gefunden');
  }

  /* ---------- Bilder laden und zeichnen ---------- */
  const leinwand = document.createElement('canvas'); leinwand.width = S; leinwand.height = S;
  const lctx = leinwand.getContext('2d', { willReadFrequently: true });
  async function ladeBild(url) {
    const img = new Image(); img.src = url; await img.decode();
    lctx.drawImage(img, 0, 0, S, S);
    const d = lctx.getImageData(0, 0, S, S).data, out = new Float32Array(P);
    for (let i = 0; i < S * S; i++) { out[i] = d[i * 4] / 255; out[S * S + i] = d[i * 4 + 1] / 255; out[2 * S * S + i] = d[i * 4 + 2] / 255; }
    return out;
  }
  function zeichne(canvas, daten, offset = 0) {
    const ctx = canvas.getContext('2d'), img = ctx.createImageData(S, S);
    for (let i = 0; i < S * S; i++) {
      img.data[i * 4] = daten[offset + i] * 255;
      img.data[i * 4 + 1] = daten[offset + S * S + i] * 255;
      img.data[i * 4 + 2] = daten[offset + 2 * S * S + i] * 255;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
  function reihe(container, daten, N, label) {
    container.innerHTML = '';
    for (let n = 0; n < N; n++) {
      const c = document.createElement('canvas'); c.width = S; c.height = S;
      c.setAttribute('role', 'img'); c.setAttribute('aria-label', label + ' ' + (n + 1));
      zeichne(c, daten, n * P); container.appendChild(c);
    }
  }

  const alle = [];
  for (let i = 0; i < meta.frames.anzahl; i++) alle.push(meta.frames.pfad + String(i).padStart(3, '0') + '.png');
  const startDateien = [];
  for (let i = 0; i < meta.frames.starts; i++) startDateien.push(meta.frames.pfad + 'start_' + i + '.png');

  /* ---------- Level 1: z in eurer Hand ---------- */
  const ZEIGE = 8;              // so viele Dimensionen von z = 32 sind anfangs als Regler sichtbar
  const zGroesse = { v32: meta.z, v4: meta.z_klein };
  const alleBilder = new Float32Array(alle.length * P);
  for (let i = 0; i < alle.length; i++) alleBilder.set(await ladeBild(alle[i]), i * P);
  const alleMu = { v32: await be.encode('v32', alleBilder, alle.length), v4: await be.encode('v4', alleBilder, alle.length) };

  /* Reihenfolge der Dimensionen: zuerst die, die sich zwischen den Spielbildern am stärksten unterscheiden.
     Jeder Regler reicht mindestens von -3 bis 3 und deckt alle Werte ab, die bei den Spielbildern vorkommen. */
  const reihenfolge = {}, bereich = {};
  for (const v of ['v32', 'v4']) {
    const Zv = zGroesse[v], mu = alleMu[v], streuung = [];
    bereich[v] = [];
    for (let j = 0; j < Zv; j++) {
      let m = 0, q = 0, lo = Infinity, hi = -Infinity;
      for (let n = 0; n < alle.length; n++) { const x = mu[n * Zv + j]; m += x; q += x * x; lo = Math.min(lo, x); hi = Math.max(hi, x); }
      m /= alle.length; streuung.push({ j, s: q / alle.length - m * m });
      bereich[v].push([Math.floor(Math.min(-3, lo - 1)), Math.ceil(Math.max(3, hi + 1))]);
    }
    reihenfolge[v] = v === 'v4' ? streuung.map((e) => e.j) : streuung.sort((a, b) => b.s - a.s).map((e) => e.j);
  }

  const L1 = { v: 'v32', nr: -1, z: null, alleZeigen: false, zeichnet: false, nochmal: false };
  const muVon = (v, nr) => alleMu[v].slice(nr * zGroesse[v], (nr + 1) * zGroesse[v]);

  function l1Regler() {
    const box = $('l1-regler'); box.innerHTML = '';
    const Zv = zGroesse[L1.v];
    let dims = reihenfolge[L1.v];
    if (L1.v === 'v32' && !L1.alleZeigen) dims = dims.slice(0, ZEIGE);
    for (const j of dims) {
      const zeile = document.createElement('div'); zeile.className = 'zregler';
      const id = 'zr-' + j;
      const lab = document.createElement('label'); lab.htmlFor = id; lab.innerHTML = 'z<sub>' + (j + 1) + '</sub>';
      const r = document.createElement('input'); r.type = 'range'; r.id = id;
      const [lo, hi] = bereich[L1.v][j];
      r.min = lo; r.max = hi; r.step = '0.05';
      L1.z[j] = Math.max(lo, Math.min(hi, L1.z[j]));
      r.value = String(L1.z[j]);
      const aus = document.createElement('output'); aus.htmlFor = id; aus.textContent = komma(L1.z[j]);
      r.oninput = () => { L1.z[j] = Number(r.value); aus.textContent = komma(L1.z[j]); l1Zeichnen(); };
      zeile.append(lab, r, aus); box.appendChild(zeile);
    }
    $('l1-zgroesse').textContent = Zv;
    $('l1-alle-zeile').hidden = L1.v !== 'v32';
    $('l1-hinweis').textContent = L1.v === 'v32' && !L1.alleZeigen
      ? `Gezeigt: die ${ZEIGE} Dimensionen mit der größten Streuung über die Spielbilder.`
      : '';
  }

  /* Dekodiert z neu. Kommen während des Zeichnens weitere Änderungen, wird danach nur einmal nachgezeichnet. */
  async function l1Zeichnen() {
    if (L1.zeichnet) { L1.nochmal = true; return; }
    L1.zeichnet = true;
    do {
      L1.nochmal = false;
      zeichne($('l1-dekodiert'), await be.decode(L1.v, new Float32Array(L1.z), 1));
    } while (L1.nochmal);
    L1.zeichnet = false;
  }

  function l1Setze(z) { L1.z = Array.from(z); l1Regler(); l1Zeichnen(); }

  function neuesBild() {
    let nr; do { nr = Math.floor(Math.random() * alle.length); } while (alle.length > 1 && nr === L1.nr);
    L1.nr = nr;
    zeichne($('l1-original'), alleBilder, nr * P);
    l1Setze(muVon(L1.v, nr));
  }

  function l1Groesse(v) {
    L1.v = v;
    $('z32').classList.toggle('an', v === 'v32'); $('z32').setAttribute('aria-pressed', String(v === 'v32'));
    $('z4').classList.toggle('an', v === 'v4'); $('z4').setAttribute('aria-pressed', String(v === 'v4'));
    l1Setze(muVon(v, L1.nr));
  }

  $('neues-bild').onclick = neuesBild;
  $('l1-zurueck').onclick = () => l1Setze(muVon(L1.v, L1.nr));
  $('l1-zufall').onclick = () => {
    const rng = WM.rng((Math.random() * 1e9) | 0), z = [];
    for (let j = 0; j < zGroesse[L1.v]; j++) z.push(rng.normal());
    l1Setze(z);
  };
  $('l1-alle').onchange = () => { L1.alleZeigen = $('l1-alle').checked; l1Regler(); };
  $('z32').onclick = () => l1Groesse('v32');
  $('z4').onclick = () => l1Groesse('v4');

  /* ---------- Aufgabe 3 ---------- */
  const stufen = meta.tau_stufen;
  const tauJetzt = () => stufen[Number($('tau').value)];
  $('tau').max = String(stufen.length - 1);
  $('tau').value = String(Math.max(0, stufen.indexOf(1.0)));
  $('traum-max').textContent = meta.traum.max_schritte;
  $('kurve-ende').textContent = meta.training.generationen;
  const zeigeTau = () => { const t = tauText(tauJetzt()); $('tau-wert').textContent = t; $('hud-tau').textContent = t; zeigeEcht(); };
  $('tau').oninput = zeigeTau;

  /* Vorab gemessener Wert für dieses τ; fehlt er, der nächstgelegene gemessene. */
  function echtEintrag(t) {
    let best = null;
    for (const s of echt.stufen) if (s.echt != null && (!best || Math.abs(s.tau - t) < Math.abs(best.tau - t))) best = s;
    return best;
  }
  function tauText(t) { return komma(t, Math.abs(t * 10 - Math.round(t * 10)) < 1e-6 ? 1 : 2); }
  function leeresMedium(text) {
    const d = document.createElement('div'); d.id = 'echt-medium'; d.className = 'gross-bild leer'; d.textContent = text;
    $('echt-medium').replaceWith(d);
  }
  function vergleichText(t) {
    const e = echtEintrag(t);
    return e ? `Vergleichswert: Ein vorab mit τ ${tauText(e.tau)} trainiertes C überlebte im echten Spiel durchschnittlich ${e.echt} Zeitschritte.` : '';
  }
  function zeigeEcht() {
    if (lokal) { if (!echtGetestet) $('echt-hinweis').textContent = vergleichText(tauJetzt()); return; }
    const e = echtEintrag(tauJetzt()), m = $('echt-medium');
    $('echt-vorsatz').textContent = 'überlebt im Schnitt';
    $('echt-schritte').textContent = e && e.echt != null ? e.echt : '–'; $('hud-echt').textContent = e && e.echt != null ? e.echt : '–';
    m.innerHTML = '';
    if (e && e.video) {
      const gif = e.video.toLowerCase().endsWith('.gif');
      const v = document.createElement(gif ? 'img' : 'video');
      v.src = e.video;
      if (!gif) { v.muted = true; v.loop = true; v.autoplay = true; v.playsInline = true; }
      else v.alt = 'Aufnahme: C im echten Spiel bei τ ' + tauText(e.tau);
      v.className = 'gross-bild'; v.setAttribute('aria-label', 'Aufnahme: C im echten Spiel bei τ ' + tauText(e.tau));
      m.replaceWith(v); v.id = 'echt-medium';
    } else {
      leeresMedium('Noch keine Aufnahme');
    }
    const genau = e && Math.abs(e.tau - tauJetzt()) < 1e-6;
    $('echt-hinweis').textContent = (e && !genau ? `Für dieses τ liegt keine Messung vor, gezeigt wird τ ${tauText(e.tau)}. ` : '')
      + 'Vorab trainiert und im echten Spiel gemessen.';
  }
  let echtGetestet = false;
  if (lokal) {
    $('echt-titel').textContent = 'IM ECHTEN SPIEL · EUER C';
    $('aufgabe-echt').textContent = `Anschließend spielt C einmal im Traum. Mit „Im echten Spiel testen“ spielt euer C ${lokal.runden} Runden im echten VizDoom.`;
    $('echt-testen').hidden = false;
    $('echt-vorsatz').textContent = 'überlebt im Schnitt';
    leeresMedium('Noch nicht getestet');
  }

  const startBilder = new Float32Array(startDateien.length * P);
  for (let i = 0; i < startDateien.length; i++) startBilder.set(await ladeBild(startDateien[i]), i * P);
  const startMu = await be.encode('v32', startBilder, startDateien.length);
  const startZ = []; for (let i = 0; i < startDateien.length; i++) startZ.push(startMu.slice(i * be.Z, (i + 1) * be.Z));

  /* ---------- Level 2: Vier Zukünfte ----------
     M träumt von einer echten Szene aus mehrmals parallel weiter, immer mit derselben Aktion.
     Weil aus der Mischverteilung von M gezogen wird, sieht jeder Traum anders aus. */
  const TRAEUME = 4, L2_SCHRITTE = 27, L2_TAU = 1.0, L2_FPS = 9;  // 27 Zeitschritte ≈ 3 Sekunden im echten Spiel
  const AKTION_NAME = { '-1': '← Links', '0': 'Stehen', '1': 'Rechts →' };
  const L2 = { nr: -1, laeuft: false, stat: {} };
  const l2Leinwand = (b) => $('l2-traum-' + b);
  const l2Knoepfe = () => [...document.querySelectorAll('#level2 [data-aktion]'), $('neue-szene')];

  function l2Tabelle() {
    const tb = $('l2-tabelle'); tb.innerHTML = '';
    const reihen = ['-1', '0', '1'].filter((a) => L2.stat[a]);
    if (!reihen.length) { tb.innerHTML = '<tr><td colspan="3" class="leer-zeile">Noch keine Verläufe.</td></tr>'; return; }
    const anteil = (a) => L2.stat[a].tot / L2.stat[a].n;
    const best = Math.min(...reihen.map(anteil));
    for (const a of reihen) {
      const s = L2.stat[a], tr = document.createElement('tr');
      for (const [i, text] of [AKTION_NAME[a], String(s.n), `${s.tot} von ${s.n}`].entries()) {
        const td = document.createElement('td'); td.textContent = text;
        if (i === 2 && reihen.length > 1 && anteil(a) === best) td.className = 'best';
        tr.appendChild(td);
      }
      tb.appendChild(tr);
    }
  }

  function neueSzene() {
    let nr; do { nr = Math.floor(Math.random() * alle.length); } while (alle.length > 1 && nr === L2.nr);
    L2.nr = nr; L2.stat = {};
    zeichne($('l2-szene'), alleBilder, nr * P);
    for (let b = 0; b < TRAEUME; b++) { zeichne(l2Leinwand(b), alleBilder, nr * P); $('l2-erg-' + b).innerHTML = '&nbsp;'; }
    $('l2-aktion').textContent = 'AKTION WÄHLEN';
    l2Tabelle();
  }

  async function traeume(a) {
    if (L2.laeuft) return;
    L2.laeuft = true; l2Knoepfe().forEach((k) => { k.disabled = true; });
    $('l2-aktion').textContent = AKTION_NAME[a].toUpperCase();
    if (window.doomBlick) window.doomBlick({ '-1': 'links', '0': 'mitte', '1': 'rechts' }[a]);
    const rng = WM.rng((Math.random() * 1e9) | 0), Z = be.Z, H = be.H, B = TRAEUME;
    const z0 = muVon('v32', L2.nr);
    let z = new Float32Array(B * Z), h = new Float32Array(B * H), c = new Float32Array(B * H);
    for (let b = 0; b < B; b++) { z.set(z0, b * Z); $('l2-erg-' + b).textContent = 'träumt …'; }
    const aktion = new Float32Array(B).fill(Number(a)), lebt = new Array(B).fill(true), takt = 1000 / L2_FPS;
    for (let t = 0; t < L2_SCHRITTE; t++) {
      const t0 = performance.now();
      const bilder = await be.decode('v32', z, B);
      for (let b = 0; b < B; b++) if (lebt[b]) zeichne(l2Leinwand(b), bilder, b * P);
      const r = await be.mStep(z, aktion, h, c, B);
      const zNeu = new Float32Array(B * Z);
      for (let b = 0; b < B; b++) {
        zNeu.set(WM.mdnSample(r.logpi, r.mu, r.logsigma, Z, be.K, L2_TAU, rng, b), b * Z);
        if (lebt[b] && rng() < WM.sigmoid(r.done[b])) {
          lebt[b] = false;
          const ctx = l2Leinwand(b).getContext('2d'); ctx.fillStyle = 'rgba(190, 0, 0, 0.5)'; ctx.fillRect(0, 0, S, S);
          if (window.doomGesicht) window.doomGesicht('au', 700);
          $('l2-erg-' + b).textContent = t === 0 ? 'getroffen nach 1 Zeitschritt' : `getroffen nach ${t + 1} Zeitschritten`;
        }
      }
      z = zNeu; if (H) { h = new Float32Array(r.h); c = new Float32Array(r.c); }
      if (!lebt.some(Boolean)) break;
      await pause(Math.max(0, takt - (performance.now() - t0)));
    }
    for (let b = 0; b < B; b++) if (lebt[b]) $('l2-erg-' + b).textContent = 'überlebt';
    if (!lebt.some(Boolean) && window.doomGesicht) window.doomGesicht('tot', 2000);
    const s = (L2.stat[a] = L2.stat[a] || { n: 0, tot: 0 });
    s.n += B; s.tot += lebt.filter((x) => !x).length;
    l2Tabelle();
    if (window.doomBlick) window.doomBlick('mitte');
    L2.laeuft = false; l2Knoepfe().forEach((k) => { k.disabled = false; });
  }

  document.querySelectorAll('#level2 [data-aktion]').forEach((k) => { k.onclick = () => traeume(k.dataset.aktion); });
  $('neue-szene').onclick = neueSzene;

  let paramsC = null, laeuft = false;
  const versuche = [];

  function kurve(werte) {
    const k = $('kurve'); k.innerHTML = '';
    const max = meta.training.max_schritte;
    for (let i = 0; i < meta.training.generationen; i++) {
      const d = document.createElement('div');
      d.style.height = (i < werte.length ? Math.max(2, werte[i] / max * 170) : 0) + 'px';
      if (i === werte.length - 1) d.className = 'letzte';
      k.appendChild(d);
    }
  }
  kurve([]);

  function starteWorker() {
    return new Promise((ok, nein) => {
      worker = new Worker('js/training-worker.js');
      worker.onmessage = (e) => { if (e.data.typ === 'bereit') ok(); else if (e.data.typ === 'fehler') nein(new Error(e.data.text)); };
      worker.onerror = (e) => nein(new Error(e.message));
      worker.postMessage({ cmd: 'init', meta, basis, ortSkript: WM.ortSkript, ortPfad: WM.ortPfad });
    });
  }

  $('trainieren').onclick = async () => {
    if (laeuft) return;
    laeuft = true; sperre(true);
    const tau = tauJetzt(), werte = [];
    kurve([]); $('train-status').textContent = 'Training startet …'; $('traum-schritte').textContent = '–';
    if (lokal) {
      echtGetestet = false; leeresMedium('Noch nicht getestet');
      $('echt-vorsatz').textContent = 'überlebt im Schnitt'; $('echt-schritte').textContent = '–'; $('hud-echt').textContent = '–';
      $('echt-hinweis').textContent = vergleichText(tau);
    }
    try {
      if (!worker) await starteWorker();
      paramsC = await new Promise((ok, nein) => {
        worker.onmessage = (e) => {
          const m = e.data;
          if (m.typ === 'runde') { werte.push(m.mittel); if (window.doomZustand) window.doomZustand(m.mittel / meta.training.max_schritte); kurve(werte); $('hud-runde').textContent = m.gen; $('train-status').textContent = `Runde ${m.gen} von ${m.von}: C überlebt im Traum durchschnittlich ${Math.round(m.mittel)} Zeitschritte.`; }
          else if (m.typ === 'fertig') { $('train-status').textContent = ''; ok(m.params); }
          else if (m.typ === 'fehler') nein(new Error(m.text));
        };
        worker.postMessage({ cmd: 'train', tau, startZ, cfg: meta.training, seed: (Math.random() * 1e9) | 0 });
      });
      const imTraum = await testImTraum(tau);
      const e = echtEintrag(tau);
      versuche.push({ tau, traum: imTraum, echt: lokal ? null : (e && e.echt != null ? e.echt : null) });
      tabelle();
    } catch (err) {
      $('train-status').textContent = 'Fehler beim Training: ' + err.message;
    }
    laeuft = false; sperre(false);
  };

  /* Während etwas läuft, sind alle Knöpfe gesperrt. */
  function sperre(an) {
    $('trainieren').disabled = an; $('tau').disabled = an;
    $('traum-nochmal').disabled = an || !paramsC;
    $('echt-testen').disabled = an || !paramsC || !versuche.length;
  }

  $('traum-nochmal').onclick = async () => {
    if (laeuft || !paramsC) return;
    laeuft = true; sperre(true);
    await testImTraum(versuche.length ? versuche[versuche.length - 1].tau : tauJetzt());
    laeuft = false; sperre(false);
  };

  /* Nur mit start.py: das gerade trainierte C an das Python-Programm schicken, das damit VizDoom spielt.
     Jeder Test bekommt eine Nummer und kommt in eine Warteschlange. Die Seite fragt den Stand dieses
     Tests regelmäßig ab, zeigt den Platz in der Schlange und danach das aktuelle Spielbild. */
  $('echt-testen').onclick = async () => {
    if (laeuft || !paramsC || !versuche.length) return;
    const v = versuche[versuche.length - 1];
    laeuft = true; sperre(true);
    const img = document.createElement('img');
    img.id = 'echt-medium'; img.className = 'gross-bild'; img.alt = 'Euer C im echten Spiel';
    $('echt-medium').replaceWith(img);
    $('echt-hinweis').textContent = 'VizDoom startet …';
    try {
      const r = await fetch('api/echt', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ params: Array.from(paramsC), tau: v.tau }) });
      const antwort = await r.json();
      if (!r.ok) throw new Error(antwort.fehler || 'HTTP ' + r.status);
      let nr = -1, s;
      for (;;) {
        const rs = await fetch('api/echt?id=' + encodeURIComponent(antwort.id), { cache: 'no-store' });
        s = await rs.json();
        if (!rs.ok) throw new Error(s.fehler || 'HTTP ' + rs.status);
        if (s.wartet) {
          const vor = s.position - 1;
          $('echt-hinweis').textContent = vor > 0 ? `Warteschlange: ${vor === 1 ? 'Noch 1 Test' : `Noch ${vor} Tests`} vor euch.` : 'Euer Test startet gleich …';
          await pause(500);
          continue;
        }
        if (s.bild && s.bild_nr !== nr) { nr = s.bild_nr; img.src = 'data:image/png;base64,' + s.bild; }
        if (s.runde) {
          $('echt-vorsatz').textContent = `Runde ${s.runde} von ${s.von}: überlebt`;
          $('echt-schritte').textContent = s.schritt;
          $('echt-hinweis').textContent = s.runde === 1 ? 'Runde 1 läuft verlangsamt, die übrigen in voller Geschwindigkeit.' : `Bisher: ${s.ergebnisse.join(', ')} Zeitschritte.`;
        }
        if (!s.laeuft) break;
        await pause(70);
      }
      if (s.fehler) throw new Error(s.fehler);
      const mittel = Math.round(s.ergebnisse.reduce((a, b) => a + b, 0) / s.ergebnisse.length);
      $('echt-vorsatz').textContent = 'überlebt im Schnitt';
      $('echt-schritte').textContent = mittel; $('hud-echt').textContent = mittel;
      if (window.doomZustand) window.doomZustand(mittel / lokal.max_schritte);
      $('echt-hinweis').textContent = '';
      echtGetestet = true;
      v.echt = mittel; tabelle();
    } catch (err) {
      $('echt-hinweis').textContent = 'Fehler beim Test im echten Spiel: ' + err.message;
    }
    laeuft = false; sperre(false);
  };

  /* Ein Traum mit dem trainierten C, Bild für Bild dekodiert und angezeigt. */
  async function testImTraum(tau) {
    const rng = WM.rng((Math.random() * 1e9) | 0), Z = be.Z, H = be.H;
    let z = new Float32Array(startZ[Math.floor(rng() * startZ.length)]);
    let h = new Float32Array(H), c = new Float32Array(H);
    const canvas = $('traum-bild'), takt = 1000 / meta.traum.fps;
    let t = 0;
    for (; t < meta.traum.max_schritte; t++) {
      const t0 = performance.now();
      zeichne(canvas, await be.decode('v32', z, 1));
      $('traum-schritte').textContent = t; $('hud-traum').textContent = t;
      const a = WM.act(paramsC, z, h, c, Z, H);
      const r = await be.mStep(z, new Float32Array([a]), h, c, 1);
      z = WM.mdnSample(r.logpi, r.mu, r.logsigma, Z, be.K, tau, rng);
      if (H) { h = new Float32Array(r.h); c = new Float32Array(r.c); }
      if (rng() < WM.sigmoid(r.done[0])) { t++; if (window.doomGesicht) window.doomGesicht('au', 900); break; }
      await pause(Math.max(0, takt - (performance.now() - t0)));
    }
    $('traum-schritte').textContent = t; $('hud-traum').textContent = t;
    return t;
  }

  function tabelle() {
    const tb = $('versuche'); tb.innerHTML = '';
    const echtWerte = versuche.map((v) => v.echt).filter((v) => v != null);
    const best = echtWerte.length ? Math.max(...echtWerte) : null;
    for (const v of versuche) {
      const tr = document.createElement('tr');
      const zellen = [tauText(v.tau), String(v.traum), v.echt == null ? '–' : String(v.echt)];
      zellen.forEach((t, i) => { const td = document.createElement('td'); td.textContent = t; if (i === 2 && v.echt != null && v.echt === best) td.className = 'best'; tr.appendChild(td); });
      tb.appendChild(tr);
    }
  }

  /* ---------- Start ---------- */
  zeigeTau();
  neuesBild();
  neueSzene();
  l2Knoepfe().forEach((k) => { k.disabled = false; });
  for (const id of ['neues-bild', 'l1-zurueck', 'l1-zufall', 'trainieren']) $(id).disabled = false;
  status(be.art === 'demo' ? 'Bereit (Demo-Modelle).' : 'Bereit.');
})();
