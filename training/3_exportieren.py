"""Schritt 3: Modelle für die Website exportieren und C pro τ testen.
- schreibt docs/models/*.onnx und docs/data/frames/*.png
- trainiert pro τ-Stufe ein C nur im Traum von M (gleiches Verfahren wie auf der Website)
- testet jedes C im echten VizDoom und speichert Ergebnis + GIF in docs/data/
- stellt docs/data/meta.json auf "backend": "onnx" """
import json
import glob
import numpy as np
import torch
from PIL import Image
import einstellungen as E
from wm import (ConvVAE, MDNRNN, MSchritt, TakeCover, verkleinern, zu_tensor,
                mdn_ziehen, c_groesse, c_aktion)

torch.manual_seed(1)
rng = np.random.default_rng(1)
MODELS = E.DOCS / "models"; FRAMES = E.DOCS / "data" / "frames"; VIDEOS = E.DOCS / "data" / "videos"
for p in (MODELS, FRAMES, VIDEOS):
    p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- laden
v32 = ConvVAE(E.Z); v32.load_state_dict(torch.load(E.CHECKPOINTS / "v32.pt", map_location="cpu")); v32.eval()
v4 = ConvVAE(E.Z_KLEIN); v4.load_state_dict(torch.load(E.CHECKPOINTS / "v4.pt", map_location="cpu")); v4.eval()
m = MDNRNN(); m.load_state_dict(torch.load(E.CHECKPOINTS / "m.pt", map_location="cpu")); m.eval()
schritt = MSchritt(m).eval()


# ---------------------------------------------------------------- ONNX-Export
class Encoder(torch.nn.Module):
    def __init__(self, v): super().__init__(); self.v = v
    def forward(self, bild): return self.v.encode(bild)


class Decoder(torch.nn.Module):
    def __init__(self, v): super().__init__(); self.v = v
    def forward(self, z): return self.v.decode(z)


def export(modell, args, datei, ein, aus, dyn):
    kw = dict(input_names=ein, output_names=aus, dynamic_axes=dyn, opset_version=17)
    try:
        torch.onnx.export(modell, args, str(MODELS / datei), dynamo=False, **kw)
    except TypeError:  # ältere PyTorch-Versionen kennen „dynamo“ nicht
        torch.onnx.export(modell, args, str(MODELS / datei), **kw)
    print("exportiert:", datei)


bild = torch.zeros(1, 3, E.BILD, E.BILD)
for name, v in (("v32", v32), ("v4", v4)):
    export(Encoder(v), (bild,), f"{name}_encoder.onnx", ["bild"], ["mu", "logvar"],
           {"bild": {0: "N"}, "mu": {0: "N"}, "logvar": {0: "N"}})
    export(Decoder(v), (torch.zeros(1, v.z),), f"{name}_decoder.onnx", ["z"], ["bild"],
           {"z": {0: "N"}, "bild": {0: "N"}})
z0, a0, h0 = torch.zeros(1, E.Z), torch.zeros(1, 1), torch.zeros(1, E.H)
export(schritt, (z0, a0, h0, h0), "m_mdnrnn.onnx", ["z", "a", "h", "c"],
       ["logpi", "mu", "logsigma", "done", "h_neu", "c_neu"],
       {k: {0: "B"} for k in ["z", "a", "h", "c", "logpi", "mu", "logsigma", "done", "h_neu", "c_neu"]})

# ---------------------------------------------------------------- Bilder für Aufgabe 1/2 und Startbilder
runden = []
for f in sorted(glob.glob(str(E.DATEN / "runden_*.npz")))[:5]:  # 500 Runden reichen für Beispielbilder
    with np.load(f) as d:  # nur einmal entpacken
        bilder, start = d["bilder"], d["start"]
    st = list(start) + [len(bilder)]
    runden += [bilder[st[i]:st[i + 1]] for i in range(len(st) - 1)]
alle = np.concatenate(runden)
for i, j in enumerate(rng.choice(len(alle), 48, replace=False)):
    Image.fromarray(alle[j]).save(FRAMES / f"{i:03d}.png")
starts = [runden[i][0] for i in rng.choice(len(runden), 8, replace=False)]
for i, b in enumerate(starts):
    Image.fromarray(b).save(FRAMES / f"start_{i}.png")
with torch.no_grad():
    start_z = v32.encode(zu_tensor(np.stack(starts)))[0]
print("Beispielbilder gespeichert")


# ---------------------------------------------------------------- C im Traum trainieren
@torch.no_grad()
def traeume(params, tau, gen):
    """B Agenten gleichzeitig im Traum. Gibt überlebte Zeitschritte zurück."""
    B = params.shape[0]
    z = start_z[torch.arange(B) % len(start_z)].clone()
    h = torch.zeros(B, E.H); c = torch.zeros(B, E.H)
    lebt = torch.ones(B, dtype=torch.bool); schritte = torch.zeros(B)
    for _ in range(E.MAX_SCHRITTE):
        a = c_aktion(params, z, h, c) * lebt
        logpi, mu, logsigma, done, h, c = schritt(z, a.unsqueeze(-1), h, c)
        z = mdn_ziehen(logpi, mu, logsigma, tau, gen)
        schritte += lebt.float()
        stirbt = torch.rand(B, generator=gen) < torch.sigmoid(done.squeeze(-1))
        lebt = lebt & ~stirbt
        if not lebt.any():
            break
    return schritte


def trainiere_c(tau, seed):
    gen = torch.Generator().manual_seed(seed)
    n, halb = c_groesse(), E.ES_POPULATION // 2
    theta = torch.zeros(n)
    for g in range(E.ES_GENERATIONEN):
        eps = torch.randn(halb, n, generator=gen)
        kand = torch.cat([theta + E.ES_SIGMA * eps, theta - E.ES_SIGMA * eps])  # erst alle +, dann alle −
        fit = traeume(kand, tau, gen)
        rang = torch.empty_like(fit); rang[fit.argsort()] = torch.arange(len(fit), dtype=torch.float)
        rang = rang / (len(fit) - 1) - 0.5
        grad = ((rang[:halb] - rang[halb:]).unsqueeze(-1) * eps).sum(0)
        theta = theta + E.ES_LERNRATE / (halb * E.ES_SIGMA) * grad
        print(f"  τ={tau}: Runde {g + 1}/{E.ES_GENERATIONEN}, im Traum im Schnitt {fit.mean():.0f} Schritte")
    traum = traeume(theta.repeat(16, 1), tau, gen).mean().item()
    return theta, traum


# ---------------------------------------------------------------- C im echten VizDoom testen
@torch.no_grad()
def teste_echt(theta, spiel, gif_datei):
    ergebnisse, gif = [], []
    for r in range(E.TEST_RUNDEN):
        roh = spiel.neu()
        h = torch.zeros(1, E.H); c = torch.zeros(1, E.H); t = 0
        for t in range(1, E.MAX_SCHRITTE + 1):
            if r == 0 and t % 2 == 1:  # jedes zweite Bild, damit die GIFs klein bleiben
                gif.append(Image.fromarray(roh))
            z = v32.encode(zu_tensor(verkleinern(roh)[None]))[0]
            a = c_aktion(theta[None], z, h, c)
            _, _, _, _, h, c = schritt(z, a.unsqueeze(-1), h, c)  # M verfolgt das echte Spiel mit
            if spiel.schritt(int(a.item())):
                break
            roh = spiel.bild()
        ergebnisse.append(t)
    if gif:
        gif[0].save(gif_datei, save_all=True, append_images=gif[1:], duration=int(2000 * E.FRAME_SKIP / 35), loop=0, optimize=True)
    return float(np.mean(ergebnisse))


spiel = TakeCover(seed=123)
stufen = []
for i, tau in enumerate(E.TAU_STUFEN):
    print(f"τ = {tau}: C im Traum trainieren …")
    theta, traum = trainiere_c(tau, seed=100 + i)
    gif = VIDEOS / f"tau_{tau:.2f}.gif"
    echt = teste_echt(theta, spiel, gif)
    print(f"τ = {tau}: im Traum {traum:.0f}, im echten VizDoom {echt:.0f} Zeitschritte")
    stufen.append({"tau": tau, "traum": round(traum), "echt": round(echt), "video": f"data/videos/{gif.name}"})
spiel.schliessen()

(E.DOCS / "data" / "echtes_spiel.json").write_text(json.dumps({
    "beispielwerte": False,
    "hinweis": f"Vorab gemessen: ein bei diesem τ im Traum trainiertes C, getestet in {E.TEST_RUNDEN} Runden im echten VizDoom (max. {E.MAX_SCHRITTE} Zeitschritte).",
    "max_schritte": E.MAX_SCHRITTE,
    "stufen": stufen,
}, ensure_ascii=False, indent=2), encoding="utf-8")

meta_pfad = E.DOCS / "data" / "meta.json"
meta = json.loads(meta_pfad.read_text(encoding="utf-8"))
meta.update({"backend": "onnx", "z": E.Z, "z_klein": E.Z_KLEIN, "h": E.H, "k": E.K, "tau_stufen": E.TAU_STUFEN})
meta["traum"]["max_schritte"] = E.MAX_SCHRITTE
meta["training"].update({"generationen": E.ES_GENERATIONEN, "population": E.ES_POPULATION,
                         "sigma": E.ES_SIGMA, "lernrate": E.ES_LERNRATE, "max_schritte": E.MAX_SCHRITTE})
meta_pfad.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print("Fertig. Die Website nutzt jetzt die echten Modelle.")
