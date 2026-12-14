"""Schritt 1: VizDoom „Take Cover“ mit zufälligen Aktionen spielen und die Bilder speichern.
Wie im Paper: Die zufällige Aktion wird jeweils ein paar Schritte lang gehalten.
Ergebnis: training/daten/runden_XXX.npz (Bilder 64×64, Aktionen, „gestorben“)."""
import numpy as np
import einstellungen as E
from wm import TakeCover, verkleinern

E.DATEN.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
spiel = TakeCover(seed=0)
paket, nr, laengen = [], 0, []


def speichern():
    global paket, nr
    if not paket:
        return
    np.savez_compressed(
        E.DATEN / f"runden_{nr:03d}.npz",
        bilder=np.concatenate([p[0] for p in paket]),
        aktionen=np.concatenate([p[1] for p in paket]),
        tot=np.concatenate([p[2] for p in paket]),
        start=np.cumsum([0] + [len(p[0]) for p in paket[:-1]]),
    )
    paket, nr = [], nr + 1


for runde in range(E.ANZAHL_RUNDEN):
    bild = spiel.neu()
    bilder, aktionen, tot = [], [], []
    halten, a = 0, 0
    for t in range(E.MAX_SCHRITTE):
        if halten == 0:
            a, halten = int(rng.choice(E.AKTIONEN)), int(rng.integers(1, 8))
        halten -= 1
        bilder.append(verkleinern(bild))
        aktionen.append(a)
        fertig = spiel.schritt(a)
        gestorben = fertig and spiel.game.is_player_dead()
        tot.append(1 if gestorben else 0)
        if fertig:
            break
        bild = spiel.bild()
    paket.append((np.stack(bilder), np.array(aktionen, np.int8), np.array(tot, np.uint8)))
    laengen.append(len(bilder))
    if len(paket) == 100:
        speichern()
    if (runde + 1) % 50 == 0:
        print(f"{runde + 1}/{E.ANZAHL_RUNDEN} Runden · überlebt im Schnitt {np.mean(laengen):.0f} Zeitschritte")
speichern()
spiel.schliessen()
print(f"Fertig: {sum(laengen)} Bilder in {E.DATEN}")
