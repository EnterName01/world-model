/* quiz.js – Auswahlfragen unter „Beantwortet“. Läuft sofort, auch bevor die Modelle geladen sind.
   Die richtige Antwort ist im HTML mit data-richtig markiert. */
(function () {
  'use strict';
  function verbinde() {
    for (const quiz of document.querySelectorAll('.quiz')) {
      const rueck = quiz.querySelector('.rueckmeldung');
      for (const opt of quiz.querySelectorAll('.option')) {
        opt.addEventListener('click', () => {
          if (quiz.classList.contains('geloest')) return;
          if (opt.hasAttribute('data-richtig')) {
            opt.classList.add('richtig');
            quiz.classList.add('geloest');
            for (const o of quiz.querySelectorAll('.option')) o.disabled = true;
            rueck.textContent = rueck.dataset.erklaerung;
            rueck.className = 'rueckmeldung gut';
            if (window.doomGesicht) window.doomGesicht('grinsen', 1500);
            quiz.dispatchEvent(new CustomEvent('frage-geloest', { bubbles: true }));
          } else {
            opt.classList.add('falsch'); opt.disabled = true;
            rueck.textContent = 'Nicht ganz. Versucht es noch einmal.';
            rueck.className = 'rueckmeldung schlecht';
            if (window.doomGesicht) window.doomGesicht('au', 700);
          }
        });
      }
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', verbinde); else verbinde();
})();
