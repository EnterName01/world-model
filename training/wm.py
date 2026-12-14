"""Modelle und Hilfsfunktionen: VizDoom-Umgebung, V (ConvVAE), M (MDN-RNN), C (linear)."""
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import einstellungen as E


def geraet():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------- VizDoom
class TakeCover:
    """VizDoom „Take Cover“ mit Freedoom-Grafiken. Bilder werden auf 64 × 64 verkleinert."""

    def __init__(self, sichtbar=False, seed=None):
        import vizdoom as vzd
        self.game = vzd.DoomGame()
        self.game.load_config(os.path.join(vzd.scenarios_path, "take_cover.cfg"))
        self.game.set_window_visible(sichtbar)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.set_episode_timeout(E.MAX_SCHRITTE * E.FRAME_SKIP + 10)
        if seed is not None:
            self.game.set_seed(seed)
        self.game.init()
        tasten = [str(b) for b in self.game.get_available_buttons()]
        self.links = [1 if "MOVE_LEFT" in t else 0 for t in tasten]
        self.rechts = [1 if "MOVE_RIGHT" in t else 0 for t in tasten]
        self.stehen = [0] * len(tasten)

    def neu(self):
        self.game.new_episode()
        return self.bild()

    def bild(self):
        s = self.game.get_state()
        if s is None:
            return None
        return s.screen_buffer  # (120, 160, 3) uint8

    def schritt(self, a):
        knopf = self.links if a < 0 else self.rechts if a > 0 else self.stehen
        self.game.make_action(knopf, E.FRAME_SKIP)
        return self.game.is_episode_finished()

    def schliessen(self):
        self.game.close()


def verkleinern(rohbild):
    """(120,160,3) uint8 → (64,64,3) uint8"""
    return np.asarray(Image.fromarray(rohbild).resize((E.BILD, E.BILD), Image.BILINEAR))


def zu_tensor(bilder_uint8):
    """(N,64,64,3) uint8 → (N,3,64,64) float 0–1"""
    x = torch.from_numpy(np.array(bilder_uint8, copy=True)).float() / 255.0
    return x.permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------- V
class ConvVAE(nn.Module):
    """Aufbau wie im Paper (Abb. 22): 4 Faltungen runter, 4 transponierte Faltungen hoch."""

    def __init__(self, z):
        super().__init__()
        self.z = z
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(1024, z)
        self.fc_logvar = nn.Linear(1024, z)
        self.fc_dec = nn.Linear(z, 1024)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(1024, 128, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 6, 2), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 6, 2), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.enc(x).reshape(x.shape[0], -1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        h = self.fc_dec(z).reshape(z.shape[0], 1024, 1, 1)
        return self.dec(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z), mu, logvar


def vae_fehler(x, x_rek, mu, logvar, z):
    rek = ((x - x_rek) ** 2).sum(dim=(1, 2, 3)).mean()
    kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1)).mean()
    kl = torch.clamp(kl, min=E.KL_TOLERANZ * z)  # KL-Toleranz wie im Paper
    return rek + kl, rek, kl


# ---------------------------------------------------------------- M
class MDNRNN(nn.Module):
    """LSTM + Mixture Density Network. Sagt aus z, Aktion und h das nächste z vorher, plus „stirbt er?“."""

    def __init__(self, z=E.Z, h=E.H, k=E.K):
        super().__init__()
        self.z, self.h, self.k = z, h, k
        self.lstm = nn.LSTM(z + 1, h, batch_first=True)
        self.mdn = nn.Linear(h, z * k * 3)
        self.done = nn.Linear(h, 1)

    def kopf(self, out):
        p = self.mdn(out)
        s = out.shape[:-1]
        p = p.reshape(*s, self.z, self.k * 3)
        logpi, mu, logsigma = p[..., :self.k], p[..., self.k:2 * self.k], p[..., 2 * self.k:]
        return logpi, mu, logsigma, self.done(out)

    def forward(self, z, a):
        out, _ = self.lstm(torch.cat([z, a], dim=-1))
        return self.kopf(out)


def mdn_fehler(logpi, mu, logsigma, ziel, maske):
    """Negative Log-Likelihood der Mischung, pro Dimension von z."""
    logpi = F.log_softmax(logpi, dim=-1)
    ziel = ziel.unsqueeze(-1)
    log_n = -0.5 * ((ziel - mu) / logsigma.exp()) ** 2 - logsigma - 0.5 * math.log(2 * math.pi)
    nll = -torch.logsumexp(logpi + log_n, dim=-1).mean(dim=-1)  # (B,T)
    return (nll * maske).sum() / maske.sum()


class MSchritt(nn.Module):
    """Ein einzelner LSTM-Schritt, für den Export und für den Traum. Teilt die Gewichte mit MDNRNN."""

    def __init__(self, m: MDNRNN):
        super().__init__()
        self.m = m
        self.zelle = nn.LSTMCell(m.z + 1, m.h)
        self.zelle.weight_ih.data = m.lstm.weight_ih_l0.data.clone()
        self.zelle.weight_hh.data = m.lstm.weight_hh_l0.data.clone()
        self.zelle.bias_ih.data = m.lstm.bias_ih_l0.data.clone()
        self.zelle.bias_hh.data = m.lstm.bias_hh_l0.data.clone()

    def forward(self, z, a, h, c):
        h_neu, c_neu = self.zelle(torch.cat([z, a], dim=-1), (h, c))
        logpi, mu, logsigma, done = self.m.kopf(h_neu)
        return logpi, mu, logsigma, done, h_neu, c_neu


def mdn_ziehen(logpi, mu, logsigma, tau, gen):
    """Wie auf der Website: Logits / τ, σ · √τ, jede Dimension einzeln."""
    w = F.softmax(logpi / tau, dim=-1)                       # (B,Z,K)
    k = torch.multinomial(w.reshape(-1, w.shape[-1]), 1, generator=gen).reshape(w.shape[:-1])
    m = torch.gather(mu, -1, k.unsqueeze(-1)).squeeze(-1)
    s = torch.gather(logsigma, -1, k.unsqueeze(-1)).squeeze(-1).exp()
    eps = torch.randn(m.shape, generator=gen)
    return m + s * math.sqrt(tau) * eps


# ---------------------------------------------------------------- C
def c_groesse():
    return E.Z + 2 * E.H + 1


def c_aktion(params, z, h, c):
    """params: (B, n). Gibt Aktionen −1/0/1 zurück (Drittel von tanh, wie im Paper)."""
    x = torch.cat([z, h, c, torch.ones(z.shape[0], 1)], dim=-1)
    y = torch.tanh((params * x).sum(-1))
    a = torch.zeros_like(y)
    a[y < -1 / 3] = -1.0
    a[y > 1 / 3] = 1.0
    return a
