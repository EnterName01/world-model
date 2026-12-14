/* intermission.js – Zwischenbildschirm wie in Doom, wenn alle Fragen eines Levels gelöst sind.
   Grafiken (FINISHED, ENTERING, TIME, Ziffern, Hintergrund) stammen aus Freedoom. */
(function () {
  'use strict';
  const LEVEL = ['level1', 'level2', 'level3'];
  const start = {};

  /* Startzeit je Level merken, sobald es zum ersten Mal geöffnet wird */
  function merkeStart() { const id = location.hash.slice(1); if (LEVEL.includes(id) && !start[id]) start[id] = Date.now(); }
  window.addEventListener('hashchange', merkeStart); merkeStart();

  const bild = (datei, klasse) => { const i = document.createElement('img'); i.src = 'doom/' + datei + '.png'; i.alt = ''; if (klasse) i.className = klasse; return i; };
  function zahl(el, text) {
    el.textContent = '';
    for (const c of String(text)) el.appendChild(c === '%' ? bild('wi-prozent') : c === ':' ? bild('wi-doppelpunkt', 'dp') : bild('wi-' + c));
  }
  function zeile(label, artBild) {
    const z = document.createElement('div'); z.className = 'wi-zeile';
    const l = artBild ? bild(artBild, 'wi-label-bild') : Object.assign(document.createElement('span'), { className: 'big wi-label', textContent: label });
    const w = document.createElement('span'); w.className = 'wi-wert';
    z.append(l, w); return { z, w };
  }

  function zeige(level, prozentErst) {
    const nr = LEVEL.indexOf(level) + 1, naechstes = LEVEL[nr];
    const sek = start[level] ? Math.round((Date.now() - start[level]) / 1000) : 0;
    const box = document.createElement('div');
    box.className = 'wi'; box.setAttribute('role', 'dialog'); box.setAttribute('aria-modal', 'true');
    box.setAttribute('aria-label', `Level ${nr} geschafft. Fragen 100 Prozent, beim ersten Versuch ${prozentErst} Prozent, Zeit ${Math.floor(sek / 60)} Minuten ${sek % 60} Sekunden.`);
    const kopf = document.createElement('div'); kopf.className = 'wi-kopf';
    kopf.append(Object.assign(document.createElement('h2'), { className: 'big wi-titel', textContent: `Level ${nr}` }), bild('wi-finished', 'wi-finished'));
    const a = zeile('Fragen'), b = zeile('Erster Versuch'), c = zeile(null, 'wi-zeit');
    const tabelle = document.createElement('div'); tabelle.className = 'wi-tabelle'; tabelle.append(a.z, b.z, c.z);
    const fuss = document.createElement('div'); fuss.className = 'wi-fuss';
    if (naechstes) fuss.append(bild('wi-entering', 'wi-entering'), Object.assign(document.createElement('p'), { className: 'big wi-naechstes', textContent: `Level ${nr + 1}` }));
    const knoepfe = document.createElement('div'); knoepfe.className = 'wi-knoepfe';
    const weiter = document.createElement('a'); weiter.className = 'knopf hell px';
    weiter.href = naechstes ? '#' + naechstes : '#menue';
    weiter.textContent = naechstes ? `WEITER ZU LEVEL ${nr + 1} ►` : '◄ ZURÜCK ZUM MENÜ';
    const bleiben = document.createElement('button'); bleiben.type = 'button'; bleiben.className = 'knopf px'; bleiben.textContent = 'IM LEVEL BLEIBEN';
    knoepfe.append(bleiben, weiter); fuss.append(knoepfe);
    box.append(kopf, tabelle, fuss);
    document.body.appendChild(box);
    if (window.bigfont) window.bigfont();
    const schliessen = () => { box.remove(); document.removeEventListener('keydown', taste); };
    const taste = (e) => { if (e.key === 'Escape') schliessen(); };
    document.addEventListener('keydown', taste);
    bleiben.onclick = schliessen; weiter.addEventListener('click', schliessen);
    weiter.focus();
    if (window.doomGesicht) window.doomGesicht('grinsen', 3000);

    /* Werte nacheinander hochzählen wie in Doom (ohne Ton) */
    const zaehle = (el, ziel, fmt) => new Promise((ok) => {
      let v = 0; const schritt = Math.max(1, Math.ceil(ziel / 25));
      const t = setInterval(() => {
        v = Math.min(ziel, v + schritt); zahl(el, fmt(v));
        if (v >= ziel) { clearInterval(t); setTimeout(ok, 350); }
      }, 33);
      if (ziel === 0) { clearInterval(t); zahl(el, fmt(0)); setTimeout(ok, 350); }
    });
    const pz = (v) => v + '%', zt = (s) => Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
    (async () => {
      await pause(500); await zaehle(a.w, 100, pz); await zaehle(b.w, prozentErst, pz); await zaehle(c.w, sek, zt);
      fuss.classList.add('da');
    })();
  }
  const pause = (ms) => new Promise((r) => setTimeout(r, ms));

  /* quiz.js meldet jede gelöste Frage; sind alle Fragen eines Levels gelöst, kommt der Zwischenbildschirm. */
  document.addEventListener('frage-geloest', (e) => {
    const level = e.target.closest('.level');
    if (!level || level.dataset.geschafft) return;
    const fragen = [...level.querySelectorAll('.quiz')];
    if (!fragen.every((q) => q.classList.contains('geloest'))) return;
    level.dataset.geschafft = '1';
    const erst = fragen.filter((q) => !q.querySelector('.option.falsch')).length;
    setTimeout(() => zeige(level.id, Math.round(100 * erst / fragen.length)), 900);
  });
})();
