/* navigation.js – zeigt immer nur einen Bildschirm: das Menü oder ein Level.
   Die Adresse (#menue, #level1 …) bestimmt, was sichtbar ist; Zurück im Browser funktioniert. */
(function () {
  'use strict';
  const LEVEL = ['level1', 'level2', 'level3'];
  function zeige() {
    const ziel = location.hash.slice(1);
    const level = LEVEL.includes(ziel) ? ziel : null;
    document.getElementById('menue').hidden = !!level;
    document.getElementById('fuss').hidden = !!level;
    document.querySelector('.leiste').hidden = !level;
    document.querySelector('.hud').hidden = !level;
    document.body.classList.toggle('im-level', !!level);
    for (const id of LEVEL) document.getElementById(id).hidden = id !== level;
    for (const a of document.querySelectorAll('.leiste a')) a.classList.toggle('an', a.getAttribute('href') === '#' + level);
    window.scrollTo(0, 0); setTimeout(() => window.scrollTo(0, 0), 0);  // der Browser springt sonst zum Anker
    if (!level) { const p = document.querySelectorAll('.menue-punkt'); (p[Math.max(0, LEVEL.indexOf(zuletzt))] || p[0]).focus({ preventScroll: true }); }
    else zuletzt = level;
  }
  let zuletzt = 'level1';
  /* Im Menü wie in Doom: Pfeiltasten wählen, Enter startet. */
  document.addEventListener('keydown', (e) => {
    if (!document.getElementById('menue').hidden && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
      const p = [...document.querySelectorAll('.menue-punkt')];
      const i = p.indexOf(document.activeElement);
      p[(i + (e.key === 'ArrowDown' ? 1 : p.length - 1)) % p.length].focus();
      e.preventDefault();
    }
  });
  window.addEventListener('hashchange', zeige);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', zeige); else zeige();
})();
