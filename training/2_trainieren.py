"""Schritt 2: V (z = 32 und z = 4) und M trainieren.
Ergebnis: training/checkpoints/v32.pt, v4.pt, m.pt"""
import glob
import time
import numpy as np
import torch
import einstellungen as E
from wm import ConvVAE, vae_fehler, MDNRNN, mdn_fehler, geraet, zu_tensor

torch.manual_seed(0)
dev = geraet()
print("Rechne auf:", dev)
E.CHECKPOINTS.mkdir(exist_ok=True)

# --- Daten laden
dateien = sorted(glob.glob(str(E.DATEN / "runden_*.npz")))
assert dateien, "Keine Daten gefunden. Erst 1_sammeln.py ausführen."
# Alle Bilder liegen in einem einzigen Array, die Runden sind nur Ausschnitte davon (spart Arbeitsspeicher).
teile_b, teile_a, teile_t, grenzen, versatz = [], [], [], [], 0
for f in dateien:
    with np.load(f) as d:  # jedes Feld nur einmal entpacken (d["bilder"] entpackt bei jedem Zugriff neu)
        bilder, aktionen, tot, start = d["bilder"], d["aktionen"], d["tot"], d["start"]
    teile_b.append(bilder); teile_a.append(aktionen); teile_t.append(tot)
    grenzen += [versatz + int(s) for s in start]
    versatz += len(bilder)
alle_bilder = np.concatenate(teile_b); del teile_b, bilder
alle_aktionen = np.concatenate(teile_a); alle_tot = np.concatenate(teile_t)
grenzen.append(versatz)
runden = [(alle_bilder[a:b], alle_aktionen[a:b], alle_tot[a:b]) for a, b in zip(grenzen[:-1], grenzen[1:])]
print(f"{len(runden)} Runden, {len(alle_bilder)} Bilder")


# --- V trainieren
def trainiere_v(z, max_minuten):
    t0 = time.time()
    v = ConvVAE(z).to(dev)
    opt = torch.optim.Adam(v.parameters(), lr=1e-3)
    n, bs = len(alle_bilder), 100
    for ep in range(E.V_EPOCHEN):
        perm = np.random.permutation(n)
        summe = 0.0
        for i in range(0, n, bs):
            x = zu_tensor(alle_bilder[perm[i:i + bs]]).to(dev)
            x_rek, mu, logvar = v(x)
            loss, rek, kl = vae_fehler(x, x_rek, mu, logvar, z)
            opt.zero_grad(); loss.backward(); opt.step()
            summe += loss.item() * len(x)
        minuten = (time.time() - t0) / 60
        print(f"V (z={z}) Epoche {ep + 1}/{E.V_EPOCHEN}: Fehler {summe / n:.1f} · {minuten:.1f} Min.")
        if minuten > max_minuten:
            print(f"Zeitlimit von {max_minuten} Min. erreicht, V (z={z}) wird gespeichert.")
            break
    v = v.cpu().eval()
    torch.save(v.state_dict(), E.CHECKPOINTS / f"v{z}.pt")
    return v


v32 = trainiere_v(E.Z, E.V32_MAX_MINUTEN)
trainiere_v(E.Z_KLEIN, E.V4_MAX_MINUTEN)

# --- alle Bilder einmal mit V32 kodieren (μ und log σ²)
with torch.no_grad():
    kodiert = []
    for b, a, t in runden:
        mu, logvar = v32.encode(zu_tensor(b))
        kodiert.append((mu, logvar, torch.from_numpy(a.astype(np.float32)), torch.from_numpy(t.astype(np.float32))))

# --- M trainieren
m = MDNRNN().to(dev)
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
pos = sum(float(t.sum()) for *_, t in kodiert)
neg = sum(float(len(t)) for *_, t in kodiert) - pos
print(f"„gestorben“ in {pos:.0f} von {pos + neg:.0f} Schritten")  # ungewichtet, damit sigmoid(done) eine echte Wahrscheinlichkeit ist
with torch.no_grad():  # Startwert: sterben ist selten (sonst stirbt C im Traum anfangs sofort)
    m.done.bias.fill_(float(np.log(max(pos, 1.0) / max(neg, 1.0))))
bs = 32
for ep in range(E.M_EPOCHEN):
    perm = np.random.permutation(len(kodiert))
    summe, anzahl = 0.0, 0
    for i in range(0, len(perm), bs):
        teil = [kodiert[j] for j in perm[i:i + bs]]
        T = max(len(mu) for mu, *_ in teil)
        B = len(teil)
        zin = torch.zeros(B, T, E.Z); zout = torch.zeros(B, T, E.Z)
        ain = torch.zeros(B, T, 1); tot = torch.zeros(B, T)
        mz = torch.zeros(B, T); md = torch.zeros(B, T)   # Masken: nächstes z / „gestorben“
        for b, (mu, logvar, a, t) in enumerate(teil):
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)  # wie im Paper: z bei jeder Epoche neu ziehen
            L = len(z)
            zin[b, :L] = z; ain[b, :L, 0] = a; tot[b, :L] = t; md[b, :L] = 1
            if L > 1:
                zout[b, :L - 1] = z[1:]; mz[b, :L - 1] = 1
        zin, zout, ain, tot, mz, md = [x.to(dev) for x in (zin, zout, ain, tot, mz, md)]
        logpi, mu_, logsigma, done = m(zin, ain)
        l_z = mdn_fehler(logpi, mu_, logsigma, zout, mz) if mz.sum() > 0 else torch.zeros((), device=dev)
        l_d = (torch.nn.functional.binary_cross_entropy_with_logits(done.squeeze(-1), tot, reduction="none") * md).sum() / md.sum()
        loss = l_z + l_d
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        summe += loss.item(); anzahl += 1
    print(f"M Epoche {ep + 1}/{E.M_EPOCHEN}: Fehler {summe / max(anzahl, 1):.3f}")
torch.save(m.cpu().state_dict(), E.CHECKPOINTS / "m.pt")
print("Fertig: Modelle in", E.CHECKPOINTS)
