/* doom.js – zeigt Zahlen mit den roten Ziffern der Doom-Statusleiste (Grafiken aus Freedoom).
   main.js schreibt weiter normalen Text in die Elemente; dieser Text bleibt für Screenreader erhalten
   und wird hier nur zusätzlich als Bild-Ziffern daneben gezeichnet. */
(function () {
  'use strict';
  const ZIELE = { 'hud-tau': '', 'hud-runde': '', 'hud-traum': '', 'hud-echt': '', 'traum-schritte': '', 'echt-schritte': '', 'tau-wert': 'gross' };
  function bild(datei, klasse) {
    const img = document.createElement('img');
    img.src = 'doom/' + datei + '.png'; img.alt = ''; if (klasse) img.className = klasse;
    return img;
  }
  function zeichne(quelle, ziel) {
    ziel.textContent = '';
    for (const z of quelle.textContent.trim()) {
      if (z >= '0' && z <= '9') ziel.appendChild(bild('n' + z));
      else if (z === ',' || z === '.') ziel.appendChild(bild('nkomma', 'komma'));
      else if (z === '–' || z === '-') ziel.appendChild(bild('nminus'));
    }
  }
  function verbinde() {
    for (const [id, art] of Object.entries(ZIELE)) {
      const el = document.getElementById(id);
      if (!el || el.dataset.ziffern) continue;
      el.dataset.ziffern = '1';
      const anzeige = document.createElement('span');
      anzeige.className = 'ziffern' + (art ? ' ' + art : '');
      anzeige.setAttribute('aria-hidden', 'true');
      el.classList.add('versteckt');
      el.after(anzeige);
      zeichne(el, anzeige);
      new MutationObserver(() => zeichne(el, anzeige)).observe(el, { childList: true, characterData: true, subtree: true });
    }
  }
  /* Gesicht in der Statusleiste, wie in Doom:
     stufe 0–4 = wie angeschlagen (0 gesund, 4 fast tot), blick = links, mitte oder rechts,
     dazu kurze Ausdrücke (au, grinsen, tot), danach wieder der normale Blick. */
  const G = { stufe: 0, blick: 'mitte', kurz: null };
  let zurueck = null;
  function zeigeGesicht() {
    const img = document.getElementById('doom-gesicht');
    if (!img) return;
    const art = G.kurz || G.blick;
    img.src = art === 'tot' ? 'doom/gesicht-tot.png' : `doom/gesicht-${G.stufe}-${art}.png`;
  }
  window.doomGesicht = function (art, ms) {
    G.kurz = art || null; zeigeGesicht();
    clearTimeout(zurueck);
    if (art && ms) zurueck = setTimeout(() => { G.kurz = null; zeigeGesicht(); }, ms);
  };
  window.doomBlick = function (richtung) { G.blick = richtung || 'mitte'; zeigeGesicht(); };
  /* anteil: 1 = C überlebt die ganze Runde (gesund), 0 = sofort getroffen (stark angeschlagen) */
  window.doomZustand = function (anteil) {
    G.stufe = Math.max(0, Math.min(4, 4 - Math.floor(Math.min(0.999, Math.max(0, anteil)) * 5)));
    zeigeGesicht();
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', verbinde); else verbinde();
})();
