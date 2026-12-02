import os
import numpy as np
import torch
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import importlib.resources as pkg_resources
import simulation_charging_profile_current.data.processed as data_pkg
from .error_generator import *

class MarkedNeuralHawkesCTLL(nn.Module):
    """
    Marked Neural Hawkes / CT-LSTM:
      - λ_total(t): softplus(lam_head(h(t)))
      - Mark-Dichte p(m|h): Mixture Density Network (GMM, diagonal cov)
      - NLL:  sum_i [ -log λ_total(t_i) - log p(m_i|h(t_i^-)) ] + ∑ Intervalle ∫ λ_total(s) ds
    """
    def __init__(self, d_mark=3, d_hidden=128, n_mixtures=5, mc_samples=8):
        super().__init__()
        self.d = d_hidden
        self.d_mark = d_mark
        self.J = n_mixtures
        self.mc_samples = mc_samples

        # Gates wie in deinem CT-LSTM
        # Wir verwenden keine diskreten Typ-Embeddings mehr.
        in_dim = 2 * d_hidden  # concat(h_minus, mark_context) -> hier nur h_minus; Mark fließt im Event-Update ein
        # Wir lassen aber das Event-Update wie gehabt mit (h_minus, m_i)-abhängigem Input
        # Lösung: wir bauen beim Event-Update ein separates MLP, das m_i in gleicher Dim wie h projiziert und mit h_minus konkatten.
        self.mark_context = nn.Sequential(
            nn.Linear(d_mark, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_hidden)
        )

        # Gates erhalten [h_minus, mark_ctx]
        gate_in = d_hidden + d_hidden
        self.W_i = nn.Linear(gate_in, d_hidden)
        self.W_f = nn.Linear(gate_in, d_hidden)
        self.W_o = nn.Linear(gate_in, d_hidden)
        self.W_z = nn.Linear(gate_in, d_hidden)

        self.to_cbar = nn.Linear(d_hidden, d_hidden)
        self.to_logdelta = nn.Linear(d_hidden, d_hidden)

        # Zeit-Head: λ_total
        self.lam_head = nn.Linear(d_hidden, 1)
        self.lam_head.bias.data += 1.5  # initial etwas >0

        # Mark-Head (MDN): gibt pi_logits[J], mu[J,d_mark], log_sigma[J,d_mark]
        mdn_out_dim = self.J + self.J * self.d_mark + self.J * self.d_mark
        self.mdn_head = nn.Linear(d_hidden, mdn_out_dim)

        # Learnable Initialwerte
        self.c0 = nn.Parameter(torch.zeros(d_hidden))
        self.cbar0 = nn.Parameter(torch.zeros(d_hidden))
        self.logdelta0 = nn.Parameter(torch.ones(d_hidden) * 0.5)
        self.o0 = nn.Parameter(torch.zeros(d_hidden))

    # ---- Dynamik wie gehabt ----
    def _decay(self, c, cbar, logdelta, dt: torch.Tensor):
        delta = F.softplus(logdelta)
        if dt.dim() == 0:
            decay = torch.exp(-delta * dt.clamp(min=0.0))
            return cbar + (c - cbar) * decay
        else:
            decay = torch.exp(-delta.unsqueeze(0) * dt.unsqueeze(-1).clamp(min=0.0))
            return cbar.unsqueeze(0) + (c - cbar).unsqueeze(0) * decay

    def _h_from_c_and_o(self, c_t, o):
        return torch.tanh(c_t) * o

    # ---- MDN-Hilfen ----
    def _mdn_params(self, h: torch.Tensor):
        """
        h: [d] oder [M,d]
        returns:
          pi_logits: [M,J] oder [J]
          mu:        [M,J,d_mark] oder [J,d_mark]
          log_sigma: [M,J,d_mark] oder [J,d_mark]
        """
        single = (h.dim() == 1)
        if single:
            h = h.unsqueeze(0)
        out = self.mdn_head(h)  # [M, mdn_out_dim]
        M = h.size(0)
        ofs = 0
        pi_logits = out[:, ofs:ofs+self.J]; ofs += self.J
        mu = out[:, ofs:ofs+self.J*self.d_mark].view(M, self.J, self.d_mark); ofs += self.J*self.d_mark
        log_sigma = out[:, ofs:ofs+self.J*self.d_mark].view(M, self.J, self.d_mark)

        if single:
            pi_logits = pi_logits.squeeze(0)
            mu = mu.squeeze(0)
            log_sigma = log_sigma.squeeze(0)
        return pi_logits, mu, log_sigma

    def _log_prob_mark(self, x: torch.Tensor, h: torch.Tensor):
        """
        x: [d_mark] oder [B, d_mark]
        h: [d]      oder [B, d]
        Rückgabe:   log p(x|h) als Skalar pro Beispiel ([B] oder scalar)
        """
        single = (x.dim() == 1)
        if single:
            x = x.unsqueeze(0)
            h = h.unsqueeze(0)
        pi_logits, mu, log_sigma = self._mdn_params(h)   # [B,J], [B,J,d], [B,J,d]
        # GMM Loglikelihood (diagonal cov)
        # log N(x | mu, sigma) = -0.5 * [ sum_d ( ((x-mu)/sigma)^2 + 2 log sigma + log(2π) ) ]
        x_exp = x.unsqueeze(1)                           # [B,1,d]
        inv_sigma = torch.exp(-log_sigma)                # [B,J,d]
        z = (x_exp - mu) * inv_sigma                     # [B,J,d]
        two_pi = x.new_tensor(2.0 * np.pi)  # gleiche Device/Dtype wie x
        log_norm = -0.5 * (
                (z ** 2).sum(dim=-1) +
                2.0 * log_sigma.sum(dim=-1) +
                self.d_mark * torch.log(two_pi)
        )

        log_pi = F.log_softmax(pi_logits, dim=-1)        # [B,J]
        log_mix = torch.logsumexp(log_pi + log_norm, dim=-1)  # [B]
        return log_mix.squeeze(0) if single else log_mix

    # ---- Event-Update mit Mark-Kontext ----
    def _event_step(self, c_minus, h_minus, x_i):
        """
        x_i: [d_mark]
        """
        mark_ctx = self.mark_context(x_i)               # [d]
        inp = torch.cat([h_minus, mark_ctx], dim=-1)    # [2d]
        i = torch.sigmoid(self.W_i(inp))
        f = torch.sigmoid(self.W_f(inp))
        o = torch.sigmoid(self.W_o(inp))
        z = torch.tanh(self.W_z(inp))
        c_i = f * c_minus + i * z
        h_i = o * torch.tanh(c_i)
        cbar_i = self.to_cbar(h_i)
        logdelta_i = self.to_logdelta(h_i)
        return h_i, c_i, o, cbar_i, logdelta_i

    # ---- NLL ----
    def forward_negloglik_marked(self, t: torch.Tensor, x: torch.Tensor, T_end: float | None = None) -> torch.Tensor:
        """
        NLL = Σ_i [ -log λ_total(t_i) - log p(x_i|h(t_i^-)) ] + Σ Intervalle ∫ λ_total(s) ds
        """
        device = self.c0.device
        t = t.to(device).float()
        x = x.to(device).float()

        if T_end is None:
            T_end = float(t[-1].item()) if len(t) > 0 else 0.0

        c = self.c0
        cbar = self.cbar0
        logdelta = self.logdelta0
        o = torch.sigmoid(self.o0)
        t_prev = torch.tensor(0.0, device=device)

        negloglik = torch.tensor(0.0, device=device)

        for i in range(len(t)):
            ti = t[i]
            dt = ti - t_prev

            # Zustand kurz vor Event
            c_minus = self._decay(c, cbar, logdelta, dt)
            h_minus = self._h_from_c_and_o(c_minus, o)

            # Punktterm: Zeit
            lam_total = F.softplus(self.lam_head(h_minus)).squeeze(-1)   # scalar
            negloglik = negloglik - torch.log(lam_total + 1e-9)

            # Punktterm: Mark
            log_p_mark = self._log_prob_mark(x[i], h_minus)
            negloglik = negloglik - log_p_mark

            # Integral über (t_{i-1}, t_i)
            if dt.item() > 0:
                u = torch.rand(self.mc_samples, device=device) * dt
                c_s = self._decay(c, cbar, logdelta, u)           # [mc,d]
                h_s = self._h_from_c_and_o(c_s, o)                # [mc,d]
                lam_s = F.softplus(self.lam_head(h_s)).squeeze(-1)  # [mc]
                integral_est = dt * lam_s.mean()
                negloglik = negloglik + integral_est

            # Event-Update mit Mark x_i
            h, c, o, cbar, logdelta = self._event_step(c_minus, h_minus, x[i])
            t_prev = ti

        # letztes Intervall
        dt_last = torch.tensor(T_end, device=device) - t_prev
        if dt_last.item() > 0:
            u = torch.rand(self.mc_samples, device=device) * dt_last
            c_s = self._decay(c, cbar, logdelta, u)
            h_s = self._h_from_c_and_o(c_s, o)
            lam_s = F.softplus(self.lam_head(h_s)).squeeze(-1)
            integral_est = dt_last * lam_s.mean()
            negloglik = negloglik + integral_est

        return negloglik

    @torch.no_grad()
    def sample_mark(self, h_minus: torch.Tensor) -> torch.Tensor:
        """
        Ziehe eine Mark x ~ p(x|h_minus) aus dem MDN (GMM diagonal).
        """
        device = h_minus.device
        pi_logits, mu, log_sigma = self._mdn_params(h_minus) # [J], [J,d], [J,d]
        probs = F.softmax(pi_logits, dim=-1).cpu().numpy()
        j = int(np.random.choice(self.J, p=probs))
        m = mu[j]                           # [d_mark]
        s = torch.exp(log_sigma[j])         # [d_mark]
        eps = torch.randn_like(m)
        return m + s * eps

    @torch.no_grad()
    def next_type_probs_from_mark_density(self,

            t: torch.Tensor,  # vergangene Eventzeiten
            x: torch.Tensor,  # vergangene Marks (standardisiert!)
            cluster_info: dict,
            n_samples: int = 2000,
            device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Heuristik: Ziehe n_samples Marks aus p(m|h_now) und mappe sie auf Clusterzentren im Originalraum.
        """
        model_device = next(self.parameters()).device
        device = torch.device(device)
        # Für diese Methode reicht es, Tensors einfach .to(model_device) zu schicken (machst du schon).
        t = t.to(device).float()
        x = x.to(device).float()

        # bis zum Ende der Sequenz den Zustand fortführen
        c = self.c0
        cbar =self.cbar0
        logdelta = self.logdelta0
        o = torch.sigmoid(self.o0)
        t_prev = torch.tensor(0.0, device=device)

        for i in range(len(t)):
            ti = t[i]
            dt = ti - t_prev
            c_minus = self._decay(c, cbar, logdelta, dt)
            h_minus = self._h_from_c_and_o(c_minus, o)
            h, c, o, cbar, logdelta = self._event_step(c_minus, h_minus, x[i])
            t_prev = ti

        # Zustand "jetzt" (zwischen Events)
        # (kein weiterer decay nötig, da h bereits h(t_last^+) ist)

        # Samples aus Mark-Dichte
        samples = []
        for _ in range(n_samples):
            samples.append(self.sample_mark(h).detach().cpu().numpy())
        samples = np.stack(samples, axis=0)  # [N, d_mark]

        # zurück in Originalraum
        m_mean = np.array(cluster_info["mark_scaler_mean"])
        m_scale = np.array(cluster_info["mark_scaler_scale"])
        samples_orig = samples * m_scale + m_mean  # [N, d_mark]

        # auf Cluster mappen (Nearest Center)
        centers = np.array(cluster_info["centers_orig"])  # [K, d_mark]
        # distanz und argmin
        d2 = ((samples_orig[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        labels = d2.argmin(axis=1)
        K = centers.shape[0]
        counts = np.bincount(labels, minlength=K)
        probs = counts / max(1, counts.sum())
        return probs

    @torch.no_grad()
    def sample_mark_custom(
            self,
            h,
            sampling_mode="mdn",
            cluster_info=None,
            manual_mean=None,
            manual_scale=None,
    ):
        """
        sampling_mode ∈ {"mdn", "cluster", "manual"}

        Gibt IMMER einen **standardisierten Mark** zurück,
        weil das Modell in standardisierten Koordinaten arbeitet.
        """

        # ---- 1) Standard: MDN-Sampling ----
        if sampling_mode == "mdn":
            return self.sample_mark(h)  # bereits standardisiert

        # ---- 2) Cluster-based Sampling ----
        if sampling_mode == "cluster":
            if cluster_info is None:
                raise ValueError("cluster_info required for sampling_mode='cluster'.")

            centers_orig = np.array(cluster_info["centers_orig"])
            m_mean = np.array(cluster_info["mark_scaler_mean"])
            m_scale = np.array(cluster_info["mark_scaler_scale"])

            # zufälliges Cluster
            k = np.random.randint(0, centers_orig.shape[0])

            # kleines Rauschen für Variation
            x_orig = centers_orig[k] + 0.05 * np.random.randn(*centers_orig[k].shape)

            # zurück in das Standardisierungs-Universum
            x_std = (x_orig - m_mean) / m_scale

            return torch.tensor(x_std, dtype=h.dtype, device=h.device)

        # ---- 3) Manuelle Skalierung ----
        if sampling_mode == "manual":
            if manual_mean is None or manual_scale is None:
                raise ValueError("manual_mean + manual_scale required for sampling_mode='manual'.")

            x_orig = manual_mean + manual_scale * np.random.randn(len(manual_mean))

            # wieder standardisieren
            x_std = (x_orig - manual_mean) / manual_scale

            return torch.tensor(x_std, dtype=h.dtype, device=h.device)

        raise ValueError(f"Unknown sampling_mode: {sampling_mode}")

def load_marked_checkpoint(path_ckpt: str, path_cfg: str, device: str = None):
    """
    Lädt MarkedNeuralHawkesCTLL aus Checkpoint + Config.
    - Kein K mehr erforderlich (anders als beim alten Multi-Typ-Modell).
    - Abwärtskompatibel: setzt sinnvolle Defaults, wenn Felder fehlen.
    """
    import numpy as np
    from typing import Any, Dict

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(path_cfg, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Abwärtskompatible Defaults
    d_mark = cfg.get("d_mark", 3)
    d_hidden = cfg.get("d_hidden", 128)
    n_mixtures = cfg.get("n_mixtures", 5)
    mc_samples = cfg.get("mc_samples", 8)

    # MarkedNeuralHawkesCTLL hat KEIN K in der Signatur!
    model = MarkedNeuralHawkesCTLL(
        d_mark=d_mark,
        d_hidden=d_hidden,
        n_mixtures=n_mixtures,
        mc_samples=mc_samples
    ).to(device)

    # State laden
    state = torch.load(path_ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    # Hinweis: mark_scaler_* optional aus der cfg lesen (für Inferenz sehr nützlich)
    # cfg kann zusätzlich enthalten:
    #   - "mark_scaler_mean": list/array
    #   - "mark_scaler_scale": list/array
    #   - ggf. "centers_orig" falls du Reporting-KMeans mit abspeicherst

    return model, cfg

import json
import pickle


class Simulation_SP2:
    """
    - lädt ein trainiertes Marked Neural Hawkes Modell
    - lädt sequence_lengths.npy
    - lädt cluster_info.pkl
    - erzeugt synthetische Sequenzen
    """

    def __init__(
        self,
        model_ckpt: str = None,
        model_cfg: str = None,
        seq_length_file: str = None,
        cluster_info_file: str = None,
        device: str = None,
        debug: bool = False,
        fault_type: int = 0,
        fault_channels = None,
        fault_params = None,
    ):
        if model_ckpt is None:
            model_ckpt = str(pkg_resources.files(data_pkg) / "../model_files/marked_neural_hawkes_bias15_total.pt")
        if model_cfg is None:
            model_cfg = str(pkg_resources.files(data_pkg) / "../model_files/nhp_config_marked_bias15_total.json")
        if cluster_info_file is None:
            cluster_info_file = str(pkg_resources.files(data_pkg) / "../model_files/cluster_info.pkl")
        if seq_length_file is None:
                seq_length_file = str(pkg_resources.files(data_pkg) / "../model_files/sequence_lengths.npy")

        # ======================
        # Device
        # ======================
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        # Globales Debug-Flag (steuert alle Debug-Prints in Methoden)
        self.debug = debug

        #fault handling
        self.fault_type = fault_type
        self.fault_channels = fault_channels
        self.fault_params = fault_params or {}
        # ======================
        # Modell laden
        # ======================
        self.model, self.cfg_loaded = load_marked_checkpoint(
            model_ckpt, model_cfg, device=device
        )
        self.model.eval()
        self.sequence = None

        # K wird nicht mehr benutzt → optional ignorieren
        self.K = self.cfg_loaded.get("K", None)

        # ======================
        # Sequenzlängen laden
        # ======================
        if not os.path.isfile(seq_length_file):
            raise FileNotFoundError(seq_length_file)

        self.sequence_lengths = np.load(seq_length_file).astype(float)
        if len(self.sequence_lengths) == 0:
            raise RuntimeError("Keine Sequenzlängen geladen.")

        if self.debug:
            print(f"Sequenzlängen geladen: {len(self.sequence_lengths)}")

        # ======================
        # cluster_info laden
        # ======================
        if not os.path.isfile(cluster_info_file):
            raise FileNotFoundError(cluster_info_file)

        with open(cluster_info_file, "rb") as f:
            self.cluster_info = pickle.load(f)

        if self.debug:
            print(f"cluster_info geladen (keys: {list(self.cluster_info.keys())})")

    # =====================================================================
    #   Simulation EINER Sequenz
    # =====================================================================
    @torch.no_grad()
    @torch.no_grad()
    @torch.no_grad()
    def simulate_sequence_old(
            self,
            T_end,
            safety_mult=1.5,
            dt_min=0.0,
            max_steps=1_000_000,
            min_M=1e-8,
            sampling_mode="mdn",
            manual_mean=None,
            manual_scale=None,
            output_scale=None,
            output_offset=None
    ):
        """
        sampling_mode ∈ {"mdn", "cluster", "manual"}
        """

        model = self.model
        device = self.device

        c = model.c0.clone()
        cbar = model.cbar0.clone()
        logdelta = model.logdelta0.clone()
        o = torch.sigmoid(model.o0.clone())

        t_curr = 0.0
        t_last = 0.0

        times = []
        marks = []

        steps = 0
        while t_curr < T_end and steps < max_steps:
            steps += 1

            # λ(t_curr)
            c_now = model._decay(c, cbar, logdelta, torch.tensor(0.0, device=device))
            h_now = model._h_from_c_and_o(c_now, o)
            lam_now = float(F.softplus(model.lam_head(h_now)).item())
            M = max(lam_now * safety_mult, min_M)

            # Vorschlags-Zeit
            w = np.random.exponential(1.0 / M)
            t_prop = t_curr + w
            if t_prop > T_end:
                break

            dt = torch.tensor(w, device=device)
            c_prop = model._decay(c, cbar, logdelta, dt)
            h_prop = model._h_from_c_and_o(c_prop, o)
            lam_prop = float(F.softplus(model.lam_head(h_prop)).item())

            accept = min(1.0, lam_prop / M)

            # akzeptiert?
            if np.random.rand() < accept and lam_prop > 0:

                # Mindestabstand
                if w < dt_min:
                    t_event = t_last + dt_min
                    dt_snap = torch.tensor(t_event - t_curr, device=device)
                    c_snap = model._decay(c, cbar, logdelta, dt_snap)
                    h_snap = model._h_from_c_and_o(c_snap, o)

                    x_event = model.sample_mark_custom(
                        h_snap,
                        sampling_mode=sampling_mode,
                        cluster_info=self.cluster_info,
                        manual_mean=manual_mean,
                        manual_scale=manual_scale,
                    )

                    h, c, o, cbar, logdelta = model._event_step(c_snap, h_snap, x_event)

                    # ---- SPEICHERN (optional rückskalieren) ----
                    x_std = x_event.cpu().numpy()
                    if output_scale is not None and output_offset is not None:
                        x_store = x_std * np.array(output_scale) + np.array(output_offset)
                    else:
                        x_store = x_std

                    times.append(float(t_event))
                    marks.append(x_store)

                    t_curr = t_event
                    t_last = t_event

                else:
                    x_event = model.sample_mark_custom(
                        h_prop,
                        sampling_mode=sampling_mode,
                        cluster_info=self.cluster_info,
                        manual_mean=manual_mean,
                        manual_scale=manual_scale,
                    )

                    h, c, o, cbar, logdelta = model._event_step(c_prop, h_prop, x_event)

                    # ---- SPEICHERN (optional rückskalieren) ----
                    x_std = x_event.cpu().numpy()
                    if output_scale is not None and output_offset is not None:
                        x_store = x_std * np.array(output_scale) + np.array(output_offset)
                    else:
                        x_store = x_std

                    times.append(float(t_prop))
                    marks.append(x_store)

                    t_curr = t_prop
                    t_last = t_prop

            else:
                # kein Event → nur Zustand aktualisieren
                c = c_prop
                t_curr = t_prop

        self.sequence = {
            "t": np.array(times, dtype=np.float32),
            "x": np.array(marks, dtype=np.float32),
        }

    def _apply_fault(
            self,
            segment,
    ):
        """
        fault_type

        0 = kein Fehler
        1 = generate_fluctuation_fault
        2 = generate_long_fluctuation_fault
        3 = generate_asynchronous_fault1
        4 = generate_asynchronous_fault2
        5 = generate_phase_loss_fault
        """

        if self.fault_type == 0:
            return segment

        segment = np.asarray(segment, dtype=float)

        if self.fault_type == 1:

            if self.fault_channels is None:
                channels = [np.random.randint(0, 3)]
            else:
                channels = list(self.fault_channels)

            segment = segment.copy()

            for channel in channels:
                faulty, _ = generate_fluctuation_fault(
                    segment[:, channel], **self.fault_params
                )

                segment[:, channel] = faulty

            return segment

        if self.fault_type == 2:

            if self.fault_channels is None:
                channels = [np.random.randint(0, 3)]
            else:
                channels = list(self.fault_channels)

            segment = segment.copy()

            for channel in channels:
                faulty, _ = generate_long_fluctuation_fault(
                    segment[:, channel], **self.fault_params
                )

                segment[:, channel] = faulty

            return segment

        if self.fault_type == 3:
            params = dict(self.fault_params)

            params["fluctuation_channel"] = (
                None
                if self.fault_channels is None
                else self.fault_channels[0]
            )

            faulty, _ = generate_asynchronous_fault1(
                segment,
                **params
            )
            faulty = np.maximum(faulty, 0.0)

            return faulty

        if self.fault_type == 4:
            params = dict(self.fault_params)

            params["affected_channels"] = (
                self.fault_channels
            )

            faulty, _ = generate_asynchronous_fault2(
                segment,
                **params
            )

            return faulty

        if self.fault_type == 5:
            faulty, _ = generate_phase_loss_fault(
                segment,
                affected_channels=self.fault_channels
            )

            return faulty

        raise ValueError(
            f"Unknown fault_type: {self.fault_type}"
        )

    @torch.no_grad()
    def simulate_sequence(
            self,
            T_end=None,  # ✅ wenn gesetzt → Option A
            safety_mult=1.5,
            dt_min=0.0,
            max_steps=1_000_000,
            min_M=1e-8,
            sampling_mode="mdn",
            manual_mean=None,
            manual_scale=None,
            output_scale=None,
            output_offset=None,
            debug = False
    ):
        """
        Simulation EINER Sequenz.

        Optionen:
        A) T_end wird explizit gesetzt → direkte Steuerung der Dauer
            (z.B. T_end = duration_seconds / 60)

        C) Wenn T_end NICHT gesetzt ist → benutze zufällige Trainingslänge
           (random.choice(self.sequence_lengths))
        """

        model = self.model
        device = self.device

        # ----------------------------------------------
        # OPTION A – T_end wird EXPLIZIT gesetzt
        # ----------------------------------------------
        if T_end is not None:
            T_target = float(T_end)

        # ----------------------------------------------
        # OPTION C – Fallback: zufällige Dauer aus Trainingsdaten
        # ----------------------------------------------
        else:
            T_target = float(random.choice(self.sequence_lengths))

        # ----------------------------------------------
        # LSTM-Initialisierung
        # ----------------------------------------------
        c = model.c0.clone()
        cbar = model.cbar0.clone()
        logdelta = model.logdelta0.clone()
        o = torch.sigmoid(model.o0.clone())

        t_curr = 0.0
        t_last = 0.0

        times = []
        marks = []

        steps = 0
        while t_curr < T_target and steps < max_steps:
            steps += 1

            # Intensität λ(t)
            c_now = model._decay(c, cbar, logdelta, torch.tensor(0.0, device=device))
            h_now = model._h_from_c_and_o(c_now, o)
            lam_now = float(F.softplus(model.lam_head(h_now)).item())
            M = max(lam_now * safety_mult, min_M)

            # Vorschlagsintervall
            w = np.random.exponential(1.0 / M)
            t_prop = t_curr + w

            if t_prop > T_target:
                break

            dt = torch.tensor(w, device=device)
            c_prop = model._decay(c, cbar, logdelta, dt)
            h_prop = model._h_from_c_and_o(c_prop, o)
            lam_prop = float(F.softplus(model.lam_head(h_prop)).item())

            accept = min(1.0, lam_prop / M)

            # Event akzeptiert?
            if np.random.rand() < accept and lam_prop > 0:

                # Mindestabstand
                if w < dt_min:
                    t_event = t_last + dt_min
                    dt_snap = torch.tensor(t_event - t_curr, device=device)
                    c_snap = model._decay(c, cbar, logdelta, dt_snap)
                    h_snap = model._h_from_c_and_o(c_snap, o)

                    x_event = model.sample_mark_custom(
                        h_snap,
                        sampling_mode=sampling_mode,
                        cluster_info=self.cluster_info,
                        manual_mean=manual_mean,
                        manual_scale=manual_scale,
                    )

                    h, c, o, cbar, logdelta = model._event_step(c_snap, h_snap, x_event)
                    x_std = x_event.cpu().numpy()

                    if output_scale is not None and output_offset is not None:
                        x_store = x_std * np.array(output_scale) + np.array(output_offset)
                    else:
                        x_store = x_std

                    times.append(float(t_event))
                    marks.append(x_store)

                    t_curr = t_event
                    t_last = t_event

                else:
                    x_event = model.sample_mark_custom(
                        h_prop,
                        sampling_mode=sampling_mode,
                        cluster_info=self.cluster_info,
                        manual_mean=manual_mean,
                        manual_scale=manual_scale,
                    )

                    h, c, o, cbar, logdelta = model._event_step(c_prop, h_prop, x_event)
                    x_std = x_event.cpu().numpy()

                    if output_scale is not None and output_offset is not None:
                        x_store = x_std * np.array(output_scale) + np.array(output_offset)
                    else:
                        x_store = x_std

                    times.append(float(t_prop))
                    marks.append(x_store)

                    t_curr = t_prop
                    t_last = t_prop

            else:
                # kein Event – nur Zustand weiterführen
                c = c_prop
                t_curr = t_prop

        self.sequence = {
            "t": np.array(times, dtype=np.float32),
            "x": np.array(marks, dtype=np.float32),
        }


    # =====================================================================
    #   SYNTHETISCHE SAMPLES GENERIEREN
    # =====================================================================
    def generate_synthetic_samples(
            self,
            n_samples=1,
            safety_mult=1.5,
            dt_min=0.02,
            sampling_mode="mdn",
            manual_mean=None,
            manual_scale=None,
            reconstruct_currents=True,
            start_currents=None
    ):
        """
        erzeugt synthetische Sequenzen:
        - x_std:   standardisierte ΔL
        - x_orig:  rückskalierte ΔL
        - currents: absolute Ströme (wenn reconstruct_currents=True)
        """

        out = []
        if self.debug:
            print(f"Generiere {n_samples} synthetische Sequenzen ...")

        mark_mean = np.array(self.cluster_info["mark_scaler_mean"])
        mark_scale = np.array(self.cluster_info["mark_scaler_scale"])

        for _ in range(n_samples):

            T_end = float(random.choice(self.sequence_lengths))

            # Standardisierte Simulation (wie bisher)
            self.simulate_sequence(
                T_end,
                safety_mult=safety_mult,
                dt_min=dt_min,
                sampling_mode=sampling_mode,
                manual_mean=manual_mean,
                manual_scale=manual_scale,
                output_scale=None,  # wichtig: keine falsche Skalierung hier!
                output_offset=None
            )

            seq = self.sequence.copy()

            # ---------------------------------------------------
            # 1) Standardisierte ΔL
            # ---------------------------------------------------
            x_std = seq["x"]  # shape (N, 3), standardisiert

            # ---------- NEU: Wenn keine Events erzeugt wurden ----------
            if x_std.size == 0:
                out.append({
                    "t": seq["t"],
                    "x_std": x_std,
                    "x_orig": np.zeros((0, mark_mean.shape[0]), dtype=np.float32),
                    "currents": None
                })
                continue


            # ---------------------------------------------------
            # 2) Rückskalierte ΔL mittels mark_scaler
            # ---------------------------------------------------
            x_orig = x_std * mark_scale + mark_mean

            # ---------------------------------------------------
            # 3) Optionale Rekonstruktion der absoluten Ströme
            # ---------------------------------------------------
            if reconstruct_currents:
                currents = self._reconstruct_absolute_currents(
                    deltas_orig=x_orig,
                    start_currents=start_currents,  # ✅ Startstrom
                    min_current=0.0,  # ✅ nie negative Ströme
                    max_current=None  # ✅ oder z.B. 32.0 setzen
                )
                currents = self._apply_fault(
                    currents
                )
            else:
                currents = None



            # ---------------------------------------------------
            # 4) Ergebnis speichern
            # ---------------------------------------------------
            out.append({
                "t": seq["t"],
                "x_std": x_std,  # ΔL standardisiert
                "x_orig": x_orig,  # ΔL in echten Ampere
                "currents": currents  # absolute Ströme
            })

        return out

    def _inverse_transform(self, x_std, scale, offset):
        """
        x_std: numpy array in standardized space
        scale, offset: lists or arrays
        Rückgabe: x_orig = x_std * scale + offset
        """
        scale = np.array(scale)
        offset = np.array(offset)
        return x_std * scale + offset

    def _reconstruct_absolute_currents(self, deltas_orig, start_currents=None, min_current=0.0, max_current=None):
        """
        Rekonstruiert absolute Ströme aus ΔL-Werten.

        deltas_orig:   (N, d_mark)   echte Δ-Ströme (Ampere)
        start_currents: (d_mark,)    absoluter Startwert in Ampere
        min_current:    untere Schranke (z.B. 0A)
        max_current:    obere Schranke (optional, z.B. 32A)
        """

        deltas_orig = np.asarray(deltas_orig)
        d = deltas_orig.shape[1]

        # ✅ Standard-Startwert
        if start_currents is None:
            cur = np.zeros(d, dtype=np.float32)
        else:
            cur = np.array(start_currents, dtype=np.float32)

        currents = [cur.copy()]

        for dlt in deltas_orig:
            cur = cur + dlt  # Integration: I += ΔI

            # ✅ Clamping gegen negative Ströme
            if min_current is not None:
                cur = np.maximum(cur, min_current)

            # ✅ Clamping gegen obere physikalische Grenze
            if max_current is not None:
                cur = np.minimum(cur, max_current)

            currents.append(cur.copy())

        return np.vstack(currents)

    def postprocess_remove_nonreturn_jumps(
            self,
            samples,
            jump_threshold=3.0,
            return_tolerance=1.0,
            window_seconds=100.0,
            start_zero_threshold: float = 0.5,
            drift_rate_threshold: float = None,  # Drift-Slope-Option
            drift_window_seconds: float = None,  # Drift-Zeitfenster
            ma_window_seconds: float = 60.0,  # Moving-Average-Zeitfenster
            cut_time_factor: float = 2.0  # zeitlicher Backoff-Faktor (z.B. 2× MA-Fenster)
     ):
        """
        Entfernt Sequenzteile, in denen:
        - Harte Sprünge auftreten ohne Rückkehr
        - Die Änderungsrate zu hoch ist (Drift-Detection)
        - Der gleitende Mittelwert vom Startniveau um > jump_threshold abweicht
        - Startkanäle ~0 sind → vollständiges Nullsetzen der Kanäle
        """

        processed = []

        for seq in samples:

            currents = seq.get("currents", None)
            t = seq.get("t", None)

            if currents is None or t is None or len(currents) <= 1:
                processed.append(seq)
                continue

            # ============================================================
            # 1) Zero-Handling (Kanäle mit Startwert ~0 komplett nullen)
            # ============================================================
            try:
                # erzwinge konsistente numpy-Arrays
                currents_arr = np.asarray(currents, dtype=float)

                if currents_arr.size != 0:
                    start_vals = currents_arr[0]
                    if np.ndim(start_vals) == 0:
                        start_vals = np.array([start_vals], dtype=float)

                    zero_ch = np.where(np.abs(start_vals) <= start_zero_threshold)[0]

                    if len(zero_ch) > 0:

                        # ✅ Ganze Kanäle nullen
                        currents_arr[:, zero_ch] = 0.0
                        seq["currents"] = currents_arr  # ✅ bleibt numpy

                        # ✅ x_orig fixen
                        if seq.get("x_orig") is not None:
                            xorig = np.asarray(seq["x_orig"], dtype=float)
                            if xorig.ndim == 2:
                                xorig[:, zero_ch] = 0.0
                            seq["x_orig"] = xorig  # ✅ numpy

                        # ✅ x_std fixen
                        if seq.get("x_std") is not None:
                            xstd = np.asarray(seq["x_std"], dtype=float)
                            if xstd.ndim == 2:
                                xstd[:, zero_ch] = 0.0
                            seq["x_std"] = xstd  # ✅ numpy




            except Exception:
                pass

            # ============================================================
            # 2) Zeitachsen vorbereiten
            # ============================================================
            t_sec = t * 60.0  # N Einträge
            t_sec_full = np.concatenate(([0.0], t_sec))  # N+1 Einträge

            currents = np.asarray(seq["currents"])
            N = len(currents) - 1

            cut_idx = None

            # ============================================================
            # 3) Analyse über alle Zeitpunkte
            # ============================================================
            for i in range(N):

                prev_level = currents[i]  # Startniveau an dieser Stelle
                t_start = t_sec_full[i]

                # Fenster für Jump/Drift/MA
                win_idx = np.where(
                    (t_sec_full >= t_start) &
                    (t_sec_full <= t_start + window_seconds)
                )[0]

                if len(win_idx) == 0:
                    continue

                future_curr = currents[win_idx]
                diff = future_curr - prev_level

                num_channels = diff.shape[1] if diff.ndim == 2 else 1
                jumped_any_channel = False

                # ============================================================
                # 4) Kanalweise Prüfung
                # ============================================================
                for ch in range(num_channels):

                    # --------------------------------------------------------
                    # (A) Harte Jump-Detection
                    # --------------------------------------------------------
                    jump_pos = np.where(
                        (diff[:, ch] > jump_threshold) |
                        (diff[:, ch] < -jump_threshold)
                    )[0]

                    # --------------------------------------------------------
                    # (B) Drift-Detection (Rate)
                    # --------------------------------------------------------
                    if drift_rate_threshold is not None and drift_window_seconds is not None:

                        drift_idx = np.where(
                            (t_sec_full >= t_start) &
                            (t_sec_full <= t_start + drift_window_seconds)
                        )[0]

                        if len(drift_idx) > 1:
                            t0 = t_sec_full[i]
                            prev = currents[i]

                            for idx2 in drift_idx[1:]:

                                dt = t_sec_full[idx2] - t0
                                if dt <= 0:
                                    continue

                                val = currents[idx2]
                                rate = np.abs((val - prev) / dt)  # A/s

                                if np.any(rate > drift_rate_threshold):
                                    cut_idx = i
                                    break

                            if cut_idx is not None:
                                break

                    # --------------------------------------------------------
                    # ✅ (C) Moving Average vom GLOBALEN Startniveau weg
                    # --------------------------------------------------------

                    global_start_level = currents[0, ch]  # echtes Startniveau des Kanals

                    ma_idx = np.where(
                        (t_sec_full >= t_start) &
                        (t_sec_full <= t_start + ma_window_seconds)
                    )[0]

                    if len(ma_idx) > 1:
                        ma_vals = currents[ma_idx, ch]
                        ma = np.mean(ma_vals)

                        # MA zu weit unter dem ursprünglichen Startniveau
                        if ma < global_start_level - jump_threshold:
                            cut_idx = i
                            break

                        # optional: MA zu weit darüber
                        if ma > global_start_level + jump_threshold:
                            cut_idx = i
                            break

                    # --------------------------------------------------------
                    # Wenn kein klassischer Jump → Return-Check überspringen
                    # --------------------------------------------------------
                    if len(jump_pos) == 0:
                        continue

                    jumped_any_channel = True

                    jump_idx_ch = win_idx[jump_pos[0]]
                    t_jump = t_sec_full[jump_idx_ch]

                    # --------------------------------------------------------
                    # (D) Rückgangsfenster prüfen
                    # --------------------------------------------------------
                    ret_idx = np.where(
                        (t_sec_full >= t_jump) &
                        (t_sec_full <= t_jump + window_seconds)
                    )[0]

                    if len(ret_idx) == 0:
                        cut_idx = i
                        break

                    return_curr = currents[ret_idx]
                    returned = np.any(
                        np.abs(return_curr[:, ch] - prev_level[ch]) <= return_tolerance
                    )

                    if not returned:
                        cut_idx = i
                        break

                # Ende Kanäle

                if cut_idx is not None:
                    break

            # ============================================================
            # 5) Kürzen oder übernehmen
            # ============================================================
            if cut_idx is None:
                processed.append(seq)
                continue

            # Berechne zeitlichen Backoff: wir halten uns an Sekunden intern
            # t_sec und t_sec_full wurden oben bereits berechnet (t in Minuten -> sekunden)
            # cut_idx ist ein Event-Index (0..N-1)
            t_violation_sec = t_sec_full[cut_idx]

            backoff = min(
                cut_time_factor * ma_window_seconds,
                0.5 * t_violation_sec
            )
            target_time_sec = max(0.0, t_violation_sec - backoff)

            # Suche letzten Event-Index mit Zeit <= target_time_sec
            # t_sec enthält N Einträge (in Sekunden)
            cut_idx2 = np.searchsorted(t_sec, target_time_sec, side="right") - 1

            # Falls kein Event mehr übrig bleibt → leeres Ergebnis für diese Sequenz
            if cut_idx2 < 0:
                if self.debug:
                    print(f"[POSTPROCESS] Sequenz komplett entfernt nach Backoff (target_time={target_time_sec:.2f}s)")
                processed.append({
                    "t": np.array([]),
                    "x_std": np.empty((0,)),
                    "x_orig": np.empty((0,)),
                    "currents": np.empty((0,))
                })
                continue

            if self.debug:
                print(f"[POSTPROCESS] Cut-Index {cut_idx} -> Backoff-Index {cut_idx2} (Zeit={t_sec[cut_idx2]:.2f}s)")

            new_seq = {
                "t": seq["t"][:cut_idx2]
            }

            for key in ["x_std", "x_orig", "currents"]:
                if seq.get(key) is not None:
                    if key == "currents":
                        new_seq[key] = seq[key][:cut_idx2 + 1]  # currents = N+1
                    else:
                        new_seq[key] = seq[key][:cut_idx2]
                else:
                    new_seq[key] = None

            processed.append(new_seq)

        return processed

    def generate_continuous_sample_old(
            self,
            duration_seconds,
            start_currents,
            block_duration_seconds=None,
            safety_mult=1.5,
            dt_min=0.02,
            sampling_mode="mdn",
            manual_mean=None,
            manual_scale=None,
            jump_threshold=5.0,
            return_tolerance=1.0,
            window_seconds=100.0
    ):
        if self.debug:
            print(">>> generate_continuous_sample stammt aus:", __file__)

        # Speicher
        full_t = []
        full_x_std = []
        full_x_orig = []
        full_currents = []
        full_curr_times = []

        # Startwerte
        total_time = 0.0
        curr_start = np.array(start_currents, dtype=float)
        mark_mean = np.array(self.cluster_info["mark_scaler_mean"])
        mark_scale = np.array(self.cluster_info["mark_scaler_scale"])
        first_block = True

        # --- FIX B ---
        MAX_ATTEMPTS = 500
        attempts = 0

        # --- gegen Mini-Blöcke ---
        MIN_BLOCK_DURATION = 5.0  # Sekunden

        # ============================================================
        #   HAUPTSCHLEIFE — läuft solange, bis Dauer erreicht ist
        # ============================================================
        while len(full_curr_times) == 0 or full_curr_times[-1] < duration_seconds:

            # --- FIX B: Endlosschleifen vermeiden ---
            attempts += 1
            if attempts > MAX_ATTEMPTS:
                raise RuntimeError(
                    f"generate_continuous_sample stuck after {MAX_ATTEMPTS} attempts "
                    f"(total_time={total_time}, target={duration_seconds})"
                )

            # 1) Block simulieren
            if block_duration_seconds is None:
                self.simulate_sequence(
                    T_end=None,
                    safety_mult=safety_mult,
                    dt_min=dt_min,
                    sampling_mode=sampling_mode,
                    manual_mean=manual_mean,
                    manual_scale=manual_scale
                )
            else:
                self.simulate_sequence(
                    T_end=block_duration_seconds / 60,
                    safety_mult=safety_mult,
                    dt_min=dt_min,
                    sampling_mode=sampling_mode,
                    manual_mean=manual_mean,
                    manual_scale=manual_scale
                )

            seq = self.sequence.copy()
            x_std = seq["x"]
            t_raw = seq["t"]

            # Keine Events → Block verwerfen
            if x_std.size == 0:
                if self.debug:
                    print("Block ohne Events – überspringe…")
                continue

            # 2) Rückskalieren + Ströme rekonstruieren
            x_orig = x_std * mark_scale + mark_mean

            currents = self._reconstruct_absolute_currents(
                deltas_orig=x_orig,
                start_currents=curr_start,
                min_current=0.0
            )

            # 3) Postprocessing
            cleaned = self.postprocess_remove_nonreturn_jumps(
                [{"t": t_raw, "x_std": x_std, "x_orig": x_orig, "currents": currents}],
                jump_threshold=jump_threshold,
                return_tolerance=return_tolerance,
                window_seconds=window_seconds
            )[0]

            # --- FIX C ---
            t = cleaned["t"]
            if t is None or len(t) == 0:
                if self.debug:
                    print("Block komplett weggefiltert – überspringe…")
                continue

            x_std = cleaned["x_std"]
            x_orig = cleaned["x_orig"]
            currents = cleaned["currents"]

            # Zeit normalisieren
            t_sec = t * 60.0
            t_sec = t_sec - t_sec[0]
            block_duration = t_sec[-1]

            # Mini-Block vermeiden
            if block_duration < MIN_BLOCK_DURATION:
                if self.debug:
                    print(f"Block zu kurz ({block_duration:.2f}s < {MIN_BLOCK_DURATION}s) – überspringe…")
                continue

            # 4) Events anhängen
            if first_block:
                full_t = list(t_sec)
                curr_times_block = np.concatenate(([0.0], t_sec))
            else:
                full_t.extend((t_sec + total_time).tolist())
                curr_times_block = np.concatenate(([total_time], total_time + t_sec))

            full_x_std.extend(x_std.tolist())
            full_x_orig.extend(x_orig.tolist())
            full_currents.extend(currents.tolist())
            full_curr_times.extend(curr_times_block.tolist())

            # Fortschritt übernehmen
            total_time = full_t[-1]
            curr_start = full_currents[-1]
            first_block = False

            if self.debug:
                print(f"Zwischenstand: last_t={full_t[-1]:.2f}, "
                      f"last_curr_time={full_curr_times[-1]:.2f}, "
                      f"Ziel={duration_seconds}")

        # ============================================================
        # TRIM FINAL – künstlichen Endpunkt ANWENDEN
        # ============================================================
        full_t = np.array(full_t)
        full_x_std = np.array(full_x_std)
        full_x_orig = np.array(full_x_orig)
        full_currents = np.array(full_currents)
        full_curr_times = np.array(full_curr_times)

        mask_t = full_t < duration_seconds
        mask_c = full_curr_times < duration_seconds

        full_t = np.append(full_t[mask_t], duration_seconds)
        full_curr_times = np.append(full_curr_times[mask_c], duration_seconds)

        last_std = full_x_std[mask_t][-1]
        last_orig = full_x_orig[mask_t][-1]
        last_curr = full_currents[mask_c][-1]

        full_x_std = np.vstack([full_x_std[mask_t], last_std])
        full_x_orig = np.vstack([full_x_orig[mask_t], last_orig])
        full_currents = np.vstack([full_currents[mask_c], last_curr])

        if self.debug:
            print(
                f"[DEBUG] FINAL: Events-Ende={full_t[-1]:.2f}  "
                f"Currents-Ende={full_curr_times[-1]:.2f}  "
                f"Ziel={duration_seconds}"
            )

        return {
            "t": full_t,
            "x_std": full_x_std,
            "x_orig": full_x_orig,
            "currents": full_currents
        }

    def generate_continuous_sample(
            self,
            duration_seconds,
            start_currents,
            block_duration_seconds=None,
            safety_mult=1.5,
            dt_min=0.02,
            sampling_mode="mdn",
            manual_mean=None,
            manual_scale=None,
            jump_threshold=5.0,
            return_tolerance=1.0,
            window_seconds=100.0,
            ma_diff=1,
            cut_time_factor=2,
            ma_time_window=100.0,
            debug = False # ✅ moving average Zeitfenster in Sekunden
    ):
        
        # Debug-Ausgaben global über self.debug steuern (nicht lokalen debug-Parameter)
        if getattr(self, "debug", False):
            print(">>> generate_continuous_sample stammt aus:", __file__)

        # Gesamthistorie (Events)
        full_t = []
        full_x_std = []
        full_x_orig = []

        # Gesamthistorie (Currents)
        full_currents = []
        full_curr_times = []

        curr_start = np.array(start_currents, dtype=float)
        mark_mean = np.array(self.cluster_info["mark_scaler_mean"])
        mark_scale = np.array(self.cluster_info["mark_scaler_scale"])

        first_block = True
        total_time = 0.0

        # ============================================================
        # HAUPTSCHLEIFE
        # ============================================================
        while len(full_curr_times) == 0 or full_curr_times[-1] < duration_seconds:

            self.simulate_sequence(
                T_end=None if block_duration_seconds is None else block_duration_seconds / 60,
                safety_mult=safety_mult,
                dt_min=dt_min,
                sampling_mode=sampling_mode,
                manual_mean=manual_mean,
                manual_scale=manual_scale
            )

            seq = self.sequence.copy()
            x_std = seq["x"]
            t_raw = seq["t"]

            if x_std.size == 0:
                continue

            # Rückskalieren
            x_orig = x_std * mark_scale + mark_mean

            currents = self._reconstruct_absolute_currents(
                deltas_orig=x_orig,
                start_currents=curr_start,
                min_current=0.0
            )

            # Lokales Postprocessing
            cleaned = self.postprocess_remove_nonreturn_jumps(
                [{"t": t_raw, "x_std": x_std, "x_orig": x_orig, "currents": currents}],
                jump_threshold=jump_threshold,
                return_tolerance=return_tolerance,
                window_seconds=window_seconds
            )[0]

            if len(cleaned["t"]) == 0:
                continue

            t_clean = cleaned["t"]
            x_std_clean = cleaned["x_std"]
            x_orig_clean = cleaned["x_orig"]
            currents_clean = cleaned["currents"]

            # Zeitachsen normalisieren
            t_sec = t_clean * 60.0
            t_sec = t_sec - t_sec[0]

            if t_sec[-1] < 1.0:
                continue

            # Block anhängen
            if first_block:
                full_t = list(t_sec)
                full_curr_times = [0.0] + full_t
            else:
                full_t.extend((t_sec + total_time).tolist())
                full_curr_times.extend(
                    np.concatenate(([total_time], total_time + t_sec)).tolist()
                )

            full_x_std.extend(x_std_clean.tolist())
            full_x_orig.extend(x_orig_clean.tolist())
            full_currents.extend(currents_clean.tolist())

            # ============================================================
            # GLOBAL POSTPROCESSING
            # ============================================================
            global_seq = {
                "t": np.array(full_t),
                "x_std": np.array(full_x_std),
                "x_orig": np.array(full_x_orig),
                "currents": np.array(full_currents)
            }

            # Merke vorherigen globalen Zeitvektor zum Vergleich
            prev_full_t = np.array(full_t) if len(full_t) > 0 else np.array([])

            cleaned_global = self.postprocess_remove_nonreturn_jumps(
                [global_seq],
                jump_threshold=jump_threshold,
                return_tolerance=return_tolerance,
                window_seconds=window_seconds,
                ma_window_seconds=ma_time_window,
                cut_time_factor=cut_time_factor
            )[0]

            new_full_t = np.array(cleaned_global["t"]) if cleaned_global.get("t") is not None else np.array([])

            # gleich wenn Länge und Werte gleich (Numerik: use allclose)
            progress = (prev_full_t.size != new_full_t.size) or (not np.allclose(prev_full_t, new_full_t))

            if not progress:
                # kein Fortschritt → ziehe statisch 10s ab (kein Multiplikator)
                extra = 10.0
                total_time = max(0.0, total_time - extra)
                if getattr(self, "debug", False):
                    print(f"[GLOBAL-POSTPROCESS] Kein Cut-Fortschritt, ziehe {extra}s ab, neuer total_time={total_time:.2f}")
            else:
                # Fortschritt erzielt → nichts tun
                pass

            full_t = cleaned_global["t"].tolist()
            full_x_std = cleaned_global["x_std"].tolist()
            full_x_orig = cleaned_global["x_orig"].tolist()
            full_currents = cleaned_global["currents"].tolist()

            # ------------------------------------------------------------
            # 6b) ZEITBASIERTES + KANALWEISES MOVING AVERAGE FILTER (30s)
            # ------------------------------------------------------------

            # Vor MA-Check: Currents und Events synchronisieren (verhindert IndexError!)
            len_t = len(full_t)
            len_c = len(full_currents)

            # Currents muss IMMER Länge t+1 haben
            if len_c > len_t + 1:
                full_currents = full_currents[:len_t + 1]
            elif len_c < len_t + 1:
                last = full_currents[-1]
                full_currents.extend([last] * (len_t + 1 - len_c))

            # Zeitachsen neu aufbauen (jetzt sicher synchron)
            t_arr = np.array([0.0] + full_t)  # Länge N+1
            currents_arr = np.array(full_currents)  # Länge N+1, shape (N+1, d)

            # Wenige Daten → kein MA möglich
            if len(currents_arr) > 5:
                d = currents_arr.shape[1]  # Anzahl Kanäle
                ma_window_seconds = ma_time_window

                first_vals = currents_arr[0]  # Startwert pro Kanal
                cut_idx = None

                # ------------------------------------------------------------
                # Kanalweise Zeitfenster-MA
                # ------------------------------------------------------------
                for ch in range(d):

                    c = currents_arr[:, ch]
                    ma_vals = np.zeros_like(c)

                    # Zeitbasierte Gleitfensterbildung
                    for i in range(len(c)):
                        t_now = t_arr[i]
                        t_start = t_now - ma_window_seconds
                        if t_start < 0:
                            t_start = 0

                        # schnellster Weg: binäre Suche (O(log N))
                        start_idx = np.searchsorted(t_arr, t_start, side="left")

                        window_slice = c[start_idx:i + 1]
                        if len(window_slice) == 0:
                            ma_vals[i] = first_vals[ch]
                        else:
                            ma_vals[i] = np.mean(window_slice)

                    # Abweichung prüfen
                    diff = np.abs(ma_vals - first_vals[ch])
                    bad = np.where(diff > ma_diff)[0]

                    if bad.size > 0:
                        idx = bad[0]
                        if cut_idx is None or idx < cut_idx:
                            cut_idx = idx

                # ------------------------------------------------------------
                # GLOBAL KÜRZEN FALLS NÖTIG
                # ------------------------------------------------------------
                if cut_idx is not None:
                    if getattr(self, "debug", False):
                        print(f"[MA-TIME-CUT] Abweichung bei Index {cut_idx}")

                    # =============================================================
                    # Zusätzliche Kürzung: 2× das MA-Zeitfenster zurückgehen
                    # =============================================================
                    # ================================
                    # Sicherstellen, dass cut_idx in Event-Bereich liegt
                    # ================================
                    max_event_index = len(full_t) - 1

                    if max_event_index < 0:
                        # Nichts mehr vorhanden
                        if getattr(self, "debug", False):
                            print("[MA-TIME-CUT] Sequenz komplett leer nach Kürzung")
                        return {
                            "t": np.array([]),
                            "x_std": np.empty((0,)),
                            "x_orig": np.empty((0,)),
                            "currents": np.empty((0,))
                        }

                    # Falls cut_idx außerhalb der Event-Länge liegt → auf max kürzen
                    if cut_idx > max_event_index:
                        cut_idx = max_event_index

                    # Jetzt sicher
                    t_violation = full_t[cut_idx]

                    backoff = min(
                        cut_time_factor * ma_window_seconds,
                        0.5 * t_violation
                    ) # z.B. 2×30s = 60s zurück

                    target_time = max(0.0, t_violation - backoff)  # minimale Zeit = 0

                    # nächster gültiger Index <= target_time
                    cut_idx2 = np.searchsorted(full_t, target_time, side="right") - 1
                    cut_idx2 = max(0, cut_idx2)  # Safety

                    if getattr(self, "debug", False):
                        print(f"[MA-TIME-CUT] Kürze zusätzlich bis Index {cut_idx2} (Zeit={full_t[cut_idx2]:.2f}s)")

                    # Events bis Index cut_idx2 behalten
                    full_t = full_t[:cut_idx2]
                    full_x_std = full_x_std[:cut_idx2]
                    full_x_orig = full_x_orig[:cut_idx2]

                    # Currents bis Index cut_idx2 + 1
                    full_currents = full_currents[:cut_idx2 + 1]

                    # Zeitachse neu generieren
                    full_curr_times = [0.0] + full_t

            # ============================================================
            # LENGTH FIX
            # ============================================================
            len_t = len(full_t)
            len_c = len(full_currents)

            if len_c > len_t + 1:
                full_currents = full_currents[:len_t + 1]
            elif len_c < len_t + 1:
                last = full_currents[-1]
                full_currents.extend([last] * (len_t + 1 - len_c))

            full_curr_times = [0.0] + full_t

            total_time = full_t[-1] if len(full_t) else 0.0
            curr_start = full_currents[-1] if len(full_currents) else curr_start
            first_block = False

            if getattr(self, "debug", False):
                print(
                    f"Zwischenstand: last_t={total_time:.2f}, last_curr_time={full_curr_times[-1]:.2f}, Ziel={duration_seconds}")

        # ============================================================
        # FINAL TRIMMING
        # ============================================================
        full_t = np.array(full_t)
        full_x_std = np.array(full_x_std)
        full_x_orig = np.array(full_x_orig)
        full_currents = np.array(full_currents)
        full_curr_times = np.array(full_curr_times)

        mask_t = full_t < duration_seconds
        mask_c = full_curr_times < duration_seconds

        full_t = np.append(full_t[mask_t], duration_seconds)
        full_curr_times = np.append(full_curr_times[mask_c], duration_seconds)

        last_std = full_x_std[mask_t][-1]
        last_orig = full_x_orig[mask_t][-1]
        last_curr = full_currents[mask_c][-1]

        full_x_std = np.vstack([full_x_std[mask_t], last_std])
        full_x_orig = np.vstack([full_x_orig[mask_t], last_orig])
        full_currents = np.vstack([full_currents[mask_c], last_curr])

        if getattr(self, "debug", False):
            print(
                f"[DEBUG] FINAL: Events-Ende={full_t[-1]:.2f} Currents-Ende={full_curr_times[-1]:.2f} Ziel={duration_seconds}")

        full_currents_faulty = self._apply_fault(
                full_currents
            )
        
        return {
            "t": full_t,
            "x_std": full_x_std,
            "x_orig": full_x_orig,
            "currents": full_currents_faulty,
            "currents_clean": full_currents
        }

    import numpy as np

    def convert_sim_output_to_1s(self, sim_output, duration_seconds):
        """
        Wandelt den Output von generate_continuous_sample() in ein 1-Hz-Signal um.

        Parameters:
            sim_output: dict
                Output von generate_continuous_sample() mit Keys:
                - "t"        : Event-Zeitpunkte (Array Länge N)
                - "currents" : Absolute Currents (Array Länge N+1, 3 Kanäle)
            duration_seconds: int
                Gewünschte Gesamtdauer des resultierenden Signals in Sekunden.

        Returns:
            out: np.ndarray shape (duration_seconds, 3)
                Stückweise konstante Ströme pro Sekunde.
        """

        currents = np.asarray(sim_output["currents"])  # (N+1, 3)
        t_events = np.asarray(sim_output["t"])  # (N,)

        # vollständige Zeitpunkte für currents → prepend 0.0
        curr_times = np.concatenate([[0.0], t_events])  # (N+1,)

        duration = int(duration_seconds)
        num_channels = currents.shape[1]

        # Output-Array
        out = np.zeros((duration, num_channels))

        idx = 0
        for t in range(duration):
            # Finde den gültigen Event-Index
            while idx + 1 < len(curr_times) and curr_times[idx + 1] <= t:
                idx += 1
            out[t] = currents[idx]

        return out
    
    def generate_continuous_batch(
            self,
            n_samples,
            duration_seconds,
            start_currents,
            block_duration_seconds=None,  # ✅ None = Option C (random), sonst Option A (fixer Block)
            safety_mult=1.5,
            dt_min=0.02,
            sampling_mode="mdn",
            manual_mean=None,
            manual_scale=None,
            jump_threshold=5.0,
            return_tolerance=1.0,
            window_seconds=100.0
    ):
        """
        Generiert mehrere Continuous-Samples.

        Optionen:
        A) block_duration_seconds != None
            -> feste Modellblock-Dauer, z.B. 300s
            -> verwendet simulate_sequence(T_end = block_duration / 60)

        C) block_duration_seconds == None
            -> random sequence length wie in Training (sequence_lengths.npy)
            -> verwendet simulate_sequence(T_end=None)
        """

        out = []

        for i in range(n_samples):
            sample = self.generate_continuous_sample(
                duration_seconds=duration_seconds,
                start_currents=start_currents,
                block_duration_seconds=block_duration_seconds,  # ✅ Option A/C weitergeben
                safety_mult=safety_mult,
                dt_min=dt_min,
                sampling_mode=sampling_mode,
                manual_mean=manual_mean,
                manual_scale=manual_scale,
                jump_threshold=jump_threshold,
                return_tolerance=return_tolerance,
                window_seconds=window_seconds
            )

            if sample is None:
                if getattr(self, "debug", False):
                    print("generate_continuous_sample hat None zurückgegeben – übersprungen.")
                continue

            out.append(sample)

        return out

if __name__ == "__main__":
    if __name__ == "__main__":
        # 1) Länge einmal speichern (nur beim ersten Mal nötig)
        # save_sequence_lengths(seqs, "sequence_lengths.npy")

        # 2) Generator erstellen
        gen = Simulation_SP2(
            model_ckpt="../../ladekurvenanalyse/stagnant/artifacts_neural_hawkes/marked_neural_hawkes_bias15_total.pt",
            model_cfg="../../ladekurvenanalyse/stagnant/artifacts_neural_hawkes/nhp_config_marked_bias15_total.json",
            seq_length_file="sequence_lengths.npy",
            cluster_info_file="cluster_info.pkl"
        )




    # Beispiel: Eine kontinuierliche Sequenz generieren
        sample = gen.generate_continuous_sample(
                duration_seconds=3600,  # 1 Stunde
                start_currents=[0.0, 0.0, 0.0],  # Start bei 0A
                block_duration_seconds=300,  # Option A: feste Blockdauer von 5 Minuten
                safety_mult=1.5,
                dt_min=0.02,
                sampling_mode="mdn",
                manual_mean=None,
                manual_scale=None,
                jump_threshold=5.0,
                return_tolerance=1.0,
                window_seconds=100.0
            )

    if getattr(gen, "debug", False):
        print("Generierte Sample:", sample)
