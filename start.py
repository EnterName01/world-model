"""start.py – die Website mit echtem VizDoom starten.

Liefert die Seite aus docs/ aus. Zusätzlich erscheint in Level 3 der Knopf „Im echten Spiel testen“:
Die Seite schickt das gerade trainierte C an dieses Programm, das damit VizDoom „Take Cover“ spielt
und Bild und Ergebnis zurückschickt. Mehrere Gruppen können gleichzeitig testen, die Tests laufen
nacheinander in einer Warteschlange.

    pip install -r requirements.txt
    python start.py              lokal auf diesem Laptop, öffnet den Browser
    python start.py --fenster    zusätzlich das VizDoom-Fenster zeigen
    python start.py --server     auf dem Server hinter Caddy: kein Browser, fester Port, nur 127.0.0.1
"""
import argparse
import base64
import io
import json
import os
import threading
import time
import uuid
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import onnxruntime as ort
import vizdoom as vzd
from PIL import Image

DOCS = Path(__file__).resolve().parent / "docs"
META = json.loads((DOCS / "data" / "meta.json").read_text(encoding="utf-8"))
Z, H = META["z"], META["h"]
BILD = META["bild"]
MAX_SCHRITTE = META["traum"]["max_schritte"]
FRAME_SKIP = 4          # wie beim Training: jede Aktion gilt 4 Spiel-Ticks
RUNDEN = 5              # so viele Runden spielt C pro Test
TAKT = 1 / 15           # Runde 1 läuft mit 15 Bildern pro Sekunde, damit man zusehen kann


# ---------------------------------------------------------------- Modelle (dieselben ONNX-Dateien wie im Browser)
def lade(name):
    return ort.InferenceSession(str(DOCS / META["onnx"][name]), providers=["CPUExecutionProvider"])


ENCODER = lade("v32_encoder")
M = lade("m")


def kodiere(roh):
    """Spielbild (120, 160, 3) → z (1, 32): verkleinern wie beim Training, dann der Mittelwert μ von V."""
    klein = np.asarray(Image.fromarray(roh).resize((BILD, BILD), Image.BILINEAR), dtype=np.float32) / 255.0
    x = klein.transpose(2, 0, 1)[None].copy()
    mu, _ = ENCODER.run(["mu", "logvar"], {"bild": x})
    return mu


def aktion(params, z, h, c):
    """C wie auf der Website: tanh(W · [z, h, c] + b), in Drittel geteilt → links / stehen / rechts."""
    s = params[-1] + params[:Z] @ z[0] + params[Z:Z + H] @ h[0] + params[Z + H:Z + 2 * H] @ c[0]
    y = np.tanh(s)
    return -1 if y < -1 / 3 else 1 if y > 1 / 3 else 0


def m_schritt(z, a, h, c):
    """M verfolgt das echte Spiel mit: Aus z und Aktion wird der neue Zustand h, c."""
    _, _, _, _, h_neu, c_neu = M.run(None, {"z": z, "a": np.array([[a]], np.float32), "h": h, "c": c})
    return h_neu, c_neu


# ---------------------------------------------------------------- VizDoom
class Spiel:
    def __init__(self, fenster):
        self.game = vzd.DoomGame()
        self.game.load_config(os.path.join(vzd.scenarios_path, "take_cover.cfg"))
        self.game.set_window_visible(fenster)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.set_episode_timeout(MAX_SCHRITTE * FRAME_SKIP + 10)
        self.game.init()
        tasten = [str(b) for b in self.game.get_available_buttons()]
        self.knoepfe = {
            -1: [1 if "MOVE_LEFT" in t else 0 for t in tasten],
            1: [1 if "MOVE_RIGHT" in t else 0 for t in tasten],
            0: [0] * len(tasten),
        }

    def bild(self):
        return self.game.get_state().screen_buffer  # (120, 160, 3)

    def schritt(self, a):
        self.game.make_action(self.knoepfe[a], FRAME_SKIP)
        return self.game.is_episode_finished()


# ---------------------------------------------------------------- Tests laufen nacheinander im Hintergrund, die Seite fragt den Stand ab
class Warteschlange:
    """Jede Gruppe bekommt für ihren Test eine Nummer (id). Ein einziger Hintergrund-Thread spielt die Tests
    nacheinander in VizDoom ab. Wer wartet, sieht seinen Platz in der Schlange."""

    AUFHEBEN = 15 * 60  # fertige Tests so viele Sekunden lang abrufbar halten

    def __init__(self, fenster):
        self.fenster = fenster
        self.spiel = None
        self.sperre = threading.Lock()
        self.signal = threading.Condition(self.sperre)
        self.tests = {}      # id → Stand
        self.reihe = []      # ids, die noch warten
        threading.Thread(target=self._arbeite, daemon=True).start()

    def starte(self, params, tau):
        tid = uuid.uuid4().hex[:12]
        with self.signal:
            self._aufraeumen()
            self.tests[tid] = {"id": tid, "wartet": True, "position": 0, "laeuft": False, "fertig": False,
                               "fehler": None, "tau": tau, "runde": 0, "von": RUNDEN, "schritt": 0,
                               "ergebnisse": [], "bild": None, "bild_nr": 0, "params": params, "ende": None}
            self.reihe.append(tid)
            self.signal.notify()
            return tid, len(self.reihe) + (1 if self._aktiv() else 0)

    def lies(self, tid):
        with self.sperre:
            s = self.tests.get(tid)
            if s is None:
                return None
            aus = {k: v for k, v in s.items() if k != "params"}
            aus["ergebnisse"] = list(s["ergebnisse"])
            if s["wartet"]:
                aus["position"] = self.reihe.index(tid) + 1 + (1 if self._aktiv() else 0)
            return aus

    def _aktiv(self):
        return any(s["laeuft"] for s in self.tests.values())

    def _aufraeumen(self):
        jetzt = time.time()
        for tid in [t for t, s in self.tests.items() if s["ende"] and jetzt - s["ende"] > self.AUFHEBEN]:
            del self.tests[tid]

    def _arbeite(self):
        while True:
            with self.signal:
                while not self.reihe:
                    self.signal.wait()
                tid = self.reihe.pop(0)
                s = self.tests[tid]
                s.update(wartet=False, position=0, laeuft=True)
            self._spiele(s)

    def _setze(self, s, **werte):
        with self.sperre:
            s.update(werte)

    def _zeige(self, s, roh):
        puffer = io.BytesIO()
        Image.fromarray(roh).save(puffer, format="PNG")
        with self.sperre:
            s["bild"] = base64.b64encode(puffer.getvalue()).decode("ascii")
            s["bild_nr"] += 1

    def _spiele(self, s):
        params = s["params"]
        try:
            if self.spiel is None:
                self.spiel = Spiel(self.fenster)
            for r in range(RUNDEN):
                self._setze(s, runde=r + 1, schritt=0)
                self.spiel.game.new_episode()
                roh = self.spiel.bild()
                h = np.zeros((1, H), np.float32)
                c = np.zeros((1, H), np.float32)
                t = 0
                for t in range(1, MAX_SCHRITTE + 1):
                    t0 = time.time()
                    if r == 0 or t % 4 == 0:
                        self._zeige(s, roh)
                    z = kodiere(roh)
                    a = aktion(params, z, h, c)
                    h, c = m_schritt(z, a, h, c)
                    self._setze(s, schritt=t)
                    if self.spiel.schritt(a):
                        break
                    roh = self.spiel.bild()
                    if r == 0:
                        time.sleep(max(0.0, TAKT - (time.time() - t0)))
                with self.sperre:
                    s["ergebnisse"].append(t)
            self._setze(s, laeuft=False, fertig=True, ende=time.time())
        except Exception as e:  # Fehler auf der Seite anzeigen statt still abzubrechen
            self.spiel = None   # beim nächsten Test VizDoom neu starten
            self._setze(s, laeuft=False, fertig=False, fehler=str(e), ende=time.time())


# ---------------------------------------------------------------- Server
class Anfrage(SimpleHTTPRequestHandler):
    test = None
    extensions_map = dict(SimpleHTTPRequestHandler.extensions_map,
                          **{".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
                             ".json": "application/json", ".onnx": "application/octet-stream"})

    def end_headers(self):
        # Seite und Skripte immer neu prüfen lassen, damit der Browser nach Änderungen keine alten Dateien nimmt.
        # Die großen Modelle dürfen im Cache bleiben.
        if not self.path.startswith(("/api/", "/models/")):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def antworte(self, daten, code=200):
        body = json.dumps(daten).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/status":
            return self.antworte({"vizdoom": True, "runden": RUNDEN, "max_schritte": MAX_SCHRITTE})
        if self.path.startswith("/api/echt"):
            tid = parse_qs(urlparse(self.path).query).get("id", [""])[0]
            stand = self.test.lies(tid)
            if stand is None:
                return self.antworte({"fehler": "Test nicht gefunden"}, 404)
            return self.antworte(stand)
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/echt":
            return self.antworte({"fehler": "unbekannt"}, 404)
        try:
            laenge = int(self.headers.get("Content-Length", 0))
            daten = json.loads(self.rfile.read(laenge))
            params = np.asarray(daten["params"], dtype=np.float32)
            tau = float(daten["tau"])
        except (ValueError, KeyError, TypeError):
            return self.antworte({"fehler": "Ungültige Daten"}, 400)
        if params.shape != (Z + 2 * H + 1,):
            return self.antworte({"fehler": f"C hat {params.size} statt {Z + 2 * H + 1} Parameter"}, 400)
        tid, position = self.test.starte(params, tau)
        return self.antworte({"ok": True, "id": tid, "position": position})

    def log_message(self, *args):  # Terminal ruhig halten
        pass


def main():
    ap = argparse.ArgumentParser(description="World-Models-Übung mit echtem VizDoom")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fenster", action="store_true", help="zusätzlich das VizDoom-Fenster zeigen")
    ap.add_argument("--kein-browser", action="store_true", help="Browser nicht automatisch öffnen")
    ap.add_argument("--server", action="store_true",
                    help="Betrieb auf dem Server hinter Caddy: kein Browser, genau dieser Port, nur 127.0.0.1")
    args = ap.parse_args()

    Anfrage.test = Warteschlange(args.fenster and not args.server)
    handler = partial(Anfrage, directory=str(DOCS))
    server = None
    ports = [args.port] if args.server else range(args.port, args.port + 20)
    for port in ports:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit(f"Port {args.port} ist belegt." if args.server else "Kein freier Port gefunden.")
    url = f"http://localhost:{server.server_address[1]}/"
    print(f"Läuft auf {url}  (beenden mit Ctrl + C)", flush=True)
    if not (args.kein_browser or args.server):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBeendet.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
