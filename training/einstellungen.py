"""Alle Einstellungen an einer Stelle. Pfade sind relativ zum Ordner training/."""
from pathlib import Path

HIER = Path(__file__).resolve().parent
DATEN = HIER / "daten"                 # aufgenommene Runden (nicht ins Repository)
CHECKPOINTS = HIER / "checkpoints"     # trainierte PyTorch-Modelle (nicht ins Repository)
DOCS = HIER.parent / "docs"            # die Website

# VizDoom
FRAME_SKIP = 4            # ein Zeitschritt = 4 Spiel-Tics (VizDoom läuft mit 35 Tics pro Sekunde)
MAX_SCHRITTE = 300        # 300 Zeitschritte = 1200 Tics ≈ 34 Sekunden
AKTIONEN = [-1, 0, 1]     # links, stehen, rechts

# 1) Daten sammeln
ANZAHL_RUNDEN = 2000     # Ha & Schmidhuber: 10.000. Mehr passt beim Training nicht gut in den Arbeitsspeicher.

# 2) Training
BILD = 64
Z = 32
Z_KLEIN = 4
H = 256                   # LSTM-Einheiten (Paper bei VizDoom: 512)
K = 5                     # Gauß-Komponenten im Mixture Density Network
V_EPOCHEN = 10
V32_MAX_MINUTEN = 30    # Zeitlimit für V mit z = 32 (bricht nach der laufenden Epoche ab)
V4_MAX_MINUTEN = 20     # Zeitlimit für V mit z = 4
M_EPOCHEN = 30
KL_TOLERANZ = 0.5         # wie im Paper

# 3) C im Traum trainieren und im echten Spiel testen (gleiche Werte wie auf der Website)
TAU_STUFEN = [round(0.1 + 0.05 * i, 2) for i in range(29)]  # τ von 0,10 bis 1,50 in Schritten von 0,05
ES_GENERATIONEN = 20
ES_POPULATION = 16
ES_SIGMA = 0.1
ES_LERNRATE = 0.1
TEST_RUNDEN = 20          # so oft wird jedes C im echten VizDoom getestet
