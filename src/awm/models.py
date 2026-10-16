"""World-model architectures: GRU, Transformer, RSSM, RSSM ensemble, hybrid PK/PD-RSSM.

``PKPDReference`` lives in :mod:`awm.pkpd` and is registered here so every model loads the same way.
See :mod:`awm.base` for the interface and :mod:`awm.data` for units and step conventions.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from . import pkpd
from .base import WorldModel, expand, last_valid
from .pkpd import PKPDReference

LOG2PI = math.log(2 * math.pi)


# ============================================================================ building blocks

def mlp(inp: int, hidden: int, out: int, layers: int = 2) -> nn.Sequential:
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        d = hidden
    mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


def gaussian_nll(y, mu, std, mask):
    """Masked Gaussian NLL summed over signals, averaged over batch and time."""
    nll = 0.5 * ((y - mu) / std) ** 2 + torch.log(std) + 0.5 * LOG2PI
    return (nll * mask).sum(-1).mean()


def _std(raw, min_std):
    return F.softplus(raw) + min_std


def batch_parts(batch: dict):
    ctx = {k: batch[k] for k in ("cov_raw", "pk0", "enc_obs", "enc_mask", "enc_act", "enc_len") if k in batch}
    return batch["obs"], batch["mask"], batch["act"], ctx, batch.get("phase")


def _sample(mean, std, generator):
    return mean + std * torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)


# ============================================================================ RSSM core

class RSSMCore(nn.Module):
    """Recurrent state-space core: GRU deterministic state + Gaussian stochastic state.

    ``in_dim`` is the per-step exogenous input (actions and/or phase features). With
    ``stochastic=False`` the stochastic state is replaced by its mean and the KL term by
    0.5 * ||mu_q - mu_p||^2 (E5 deterministic-residual ablation).
    """

    def __init__(self, in_dim: int, deter: int, stoch: int, hidden: int, cov_embed: int,
                 obs_dim: int = 3, enc_in: int = 6, min_std: float = 0.05, stochastic: bool = True):
        super().__init__()
        self.deter, self.stoch, self.stochastic = deter, stoch, stochastic
        self.min_std = min_std
        self.cov = nn.Linear(5, cov_embed)
        self.inp = nn.Sequential(nn.Linear(stoch + in_dim + cov_embed, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.gru = nn.GRUCell(hidden, deter)
        self.prior = mlp(deter, hidden, 2 * stoch, layers=1)
        self.enc = mlp(enc_in, hidden, hidden, layers=2)
        self.post = mlp(deter + hidden, hidden, 2 * stoch, layers=1)
        self.dec = mlp(deter + stoch, hidden, 2 * obs_dim, layers=2)

    def init(self, B, device, dtype=torch.float32):
        return (torch.zeros(B, self.deter, device=device, dtype=dtype),
                torch.zeros(B, self.stoch, device=device, dtype=dtype))

    def _stats(self, raw):
        mean, s = raw.chunk(2, -1)
        std = F.softplus(s) + 0.1 if self.stochastic else torch.zeros_like(mean)
        return mean, std

    def img_step(self, h, s, x_in, cov_e):
        parts = [s, cov_e] if x_in is None else [s, x_in, cov_e]
        h = self.gru(self.inp(torch.cat(parts, -1)), h)
        return h, self._stats(self.prior(h))

    def obs_step(self, h, prior, enc_in, any_obs):
        pm, ps = prior
        qm, qs = self._stats(self.post(torch.cat([h, self.enc(enc_in)], -1)))
        keep = any_obs.unsqueeze(-1)
        return torch.where(keep, qm, pm), torch.where(keep, qs, ps)

    def decode(self, h, s):
        mu, raw = self.dec(torch.cat([h, s], -1)).chunk(2, -1)
        return mu, _std(raw, self.min_std)

    def kl(self, post, prior, balance: float, free_bits: float):
        qm, qs = post
        pm, ps = prior
        if not self.stochastic:
            return 0.5 * ((qm - pm) ** 2).sum(-1).mean()

        def kl(m1, s1, m2, s2):
            return (torch.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5).sum(-1)

        dyn = kl(qm.detach(), qs.detach(), pm, ps)
        rep = kl(qm, qs, pm.detach(), ps.detach())
        return (balance * dyn.clamp(min=free_bits) + (1 - balance) * rep.clamp(min=free_bits)).mean()


def _enc_input(y, m):
    return torch.cat([y * m, m], -1)


# ============================================================================ RSSM

class RSSMWorldModel(WorldModel):
    family = "rssm"

    def __init__(self, cfg, norm_stats):
        super().__init__(cfg, norm_stats)
        m = self.mcfg
        in_dim = 2 + (4 if self.uses_phase else 0)
        self.core = RSSMCore(in_dim, m["deter"], m["stoch"], m["hidden"], m["cov_embed"], min_std=m["min_std"])

    def _x_in(self, act, phase):
        x = self.scaled_act(act)
        ph = self.phase_in(phase)
        return x if ph is None else torch.cat([x, ph], -1)

    def _filter(self, obs, mask, act, ctx, phase, sample: bool):
        B, T, _ = obs.shape
        y = self.norm.obs(obs) * mask
        cov_e = self.core.cov(self.norm.cov(ctx["cov_raw"]))
        h, s = self.core.init(B, obs.device, obs.dtype)
        priors, posts, hs, ss = [], [], [], []
        for t in range(T):
            h, prior = self.core.img_step(h, s, self._x_in(act[:, t], phase[:, t] if phase is not None else None), cov_e)
            post = self.core.obs_step(h, prior, _enc_input(y[:, t], mask[:, t]), mask[:, t].sum(-1) > 0)
            s = post[0] + post[1] * torch.randn_like(post[1]) if sample else post[0]
            priors.append(prior), posts.append(post), hs.append(h), ss.append(s)
        return y, cov_e, priors, posts, torch.stack(hs, 1), torch.stack(ss, 1)

    def loss(self, batch):
        obs, mask, act, ctx, phase = batch_parts(batch)
        y, _, priors, posts, H, S = self._filter(obs, mask, act, ctx, phase, sample=True)
        mu, std = self.core.decode(H, S)
        nll = gaussian_nll(y, mu, std, mask)
        kl = torch.stack([self.core.kl(q, p, self.mcfg["kl_balance"], self.mcfg["free_bits"])
                          for q, p in zip(posts, priors)]).mean()
        return {"total": nll + kl, "nll": nll.detach(), "kl": kl.detach()}

    def observe(self, obs, mask, act, ctx, phase=None):
        _, cov_e, _, posts, H, _ = self._filter(obs, mask, act, ctx, phase, sample=False)
        state = {"h": H[:, -1], "post_mean": posts[-1][0], "post_std": posts[-1][1], "cov_e": cov_e}
        if phase is not None:
            state["last_phase"] = phase[:, -1]
        return state

    def rollout_init(self, state, n_samples, generator):
        h = expand(state["h"], n_samples)
        s = _sample(expand(state["post_mean"], n_samples), expand(state["post_std"], n_samples), generator)
        return {"h": h, "s": s, "cov_e": expand(state["cov_e"], n_samples)}

    def rollout_step(self, rstate, act, generator, phase=None):
        h, (pm, ps) = self.core.img_step(rstate["h"], rstate["s"], self._x_in(act, phase), rstate["cov_e"])
        s = _sample(pm, ps, generator)
        mu, std = self.core.decode(h, s)
        y = _sample(mu, std, generator)
        return self.norm.obs_inv(y), {**rstate, "h": h, "s": s, "mu": self.norm.obs_inv(mu)}

    def latent(self, rstate):
        return torch.cat([rstate["h"], rstate["s"]], -1)


# ============================================================================ GRU

class GRUWorldModel(WorldModel):
    """Deterministic GRU with a Gaussian head. Input at step t: previous observation (real, or the
    model's own sample with probability p_ss during training), its indicator, action t, covariates."""

    family = "gru"

    def __init__(self, cfg, norm_stats):
        super().__init__(cfg, norm_stats)
        m = self.mcfg
        in_dim = 6 + 2 + (4 if self.uses_phase else 0) + m["cov_embed"]
        self.cov = nn.Linear(5, m["cov_embed"])
        self.inp = nn.Sequential(nn.Linear(in_dim, m["hidden"]), nn.LayerNorm(m["hidden"]), nn.SiLU())
        self.cell = nn.GRUCell(m["hidden"], m["hidden"])
        self.head = mlp(m["hidden"], m["hidden"], 6, layers=1)
        self.train_step = 0

    def set_step(self, step: int):
        self.train_step = step

    def _p_ss(self):
        m = self.mcfg
        return m["ss_max"] * min(1.0, self.train_step / max(1, m["ss_warmup_steps"]))

    def _cell(self, h, y_prev, ind_prev, act, phase, cov_e):
        parts = [y_prev, ind_prev, self.scaled_act(act)]
        ph = self.phase_in(phase)
        if ph is not None:
            parts.append(ph)
        parts.append(cov_e)
        h = self.cell(self.inp(torch.cat(parts, -1)), h)
        mu, raw = self.head(h).chunk(2, -1)
        return h, mu, _std(raw, self.mcfg["min_std"])

    def _run(self, obs, mask, act, ctx, phase, p_ss: float):
        B, T, _ = obs.shape
        y = self.norm.obs(obs) * mask
        cov_e = self.cov(self.norm.cov(ctx["cov_raw"]))
        h = torch.zeros(B, self.mcfg["hidden"], device=obs.device, dtype=obs.dtype)
        y_prev = torch.zeros(B, 3, device=obs.device, dtype=obs.dtype)
        ind = torch.zeros_like(y_prev)
        mus, stds = [], []
        for t in range(T):
            h, mu, std = self._cell(h, y_prev, ind, act[:, t], phase[:, t] if phase is not None else None, cov_e)
            mus.append(mu), stds.append(std)
            own = (mu + std * torch.randn_like(std)).detach()
            m = mask[:, t]
            use_own = (torch.rand_like(m) < p_ss).float() if p_ss > 0 else torch.zeros_like(m)
            real = m * (1 - use_own)
            y_prev = real * y[:, t] + (1 - real) * torch.where(m > 0, own, mu.detach())
            ind = torch.maximum(m, use_own * m)
        return y, h, torch.stack(mus, 1), torch.stack(stds, 1), y_prev, ind, cov_e

    def loss(self, batch):
        obs, mask, act, ctx, phase = batch_parts(batch)
        y, _, mu, std, *_ = self._run(obs, mask, act, ctx, phase, self._p_ss() if self.training else 0.0)
        nll = gaussian_nll(y, mu, std, mask)
        return {"total": nll, "nll": nll.detach(), "p_ss": torch.tensor(self._p_ss())}

    def observe(self, obs, mask, act, ctx, phase=None):
        _, h, _, _, y_prev, ind, cov_e = self._run(obs, mask, act, ctx, phase, 0.0)
        state = {"h": h, "y_prev": y_prev, "ind": ind, "cov_e": cov_e}
        if phase is not None:
            state["last_phase"] = phase[:, -1]
        return state

    def rollout_init(self, state, n_samples, generator):
        return {k: expand(v, n_samples) for k, v in state.items() if k != "last_phase"}

    def rollout_step(self, rstate, act, generator, phase=None):
        h, mu, std = self._cell(rstate["h"], rstate["y_prev"], rstate["ind"], act, phase, rstate["cov_e"])
        y = _sample(mu, std, generator)
        return self.norm.obs_inv(y), {**rstate, "h": h, "y_prev": y, "ind": torch.ones_like(y),
                                      "mu": self.norm.obs_inv(mu)}

    def latent(self, rstate):
        return rstate["h"]


# ============================================================================ Transformer

class TransformerWorldModel(WorldModel):
    """Causal Transformer over per-step tokens [previous obs, indicator, action, phase, covariates]."""

    family = "transformer"

    def __init__(self, cfg, norm_stats):
        super().__init__(cfg, norm_stats)
        m = self.mcfg
        self.ctx_len = m["context"]
        self.feat_dim = 6 + 2 + (4 if self.uses_phase else 0)
        self.cov = nn.Linear(5, m["cov_embed"])
        self.tok = nn.Linear(self.feat_dim + m["cov_embed"], m["d_model"])
        self.pos = nn.Embedding(self.ctx_len, m["d_model"])
        layer = nn.TransformerEncoderLayer(m["d_model"], m["heads"], 4 * m["d_model"], m["dropout"],
                                           batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(layer, m["layers"], enable_nested_tensor=False)
        self.head = mlp(m["d_model"], m["d_model"], 6, layers=1)

    def _feats(self, y_prev, ind_prev, act, phase):
        parts = [y_prev, ind_prev, self.scaled_act(act)]
        ph = self.phase_in(phase)
        if ph is not None:
            parts.append(ph)
        return torch.cat(parts, -1)

    def _forward(self, feats, cov_e):
        T = feats.shape[1]
        x = self.tok(torch.cat([feats, cov_e.unsqueeze(1).expand(-1, T, -1)], -1))
        x = x + self.pos(torch.arange(T, device=feats.device))
        causal = torch.triu(torch.full((T, T), float("-inf"), device=feats.device), 1)
        hdn = self.tf(x, mask=causal, is_causal=True)
        mu, raw = self.head(hdn).chunk(2, -1)
        return hdn, mu, _std(raw, self.mcfg["min_std"])

    def _seq_feats(self, obs, mask, act, phase):
        y = self.norm.obs(obs) * mask
        y_prev = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
        m_prev = torch.cat([torch.zeros_like(mask[:, :1]), mask[:, :-1]], 1)
        return y, self._feats(y_prev, m_prev, act, phase)

    def loss(self, batch):
        obs, mask, act, ctx, phase = batch_parts(batch)
        obs, mask, act = obs[:, -self.ctx_len:], mask[:, -self.ctx_len:], act[:, -self.ctx_len:]
        phase = phase[:, -self.ctx_len:] if phase is not None else None
        y, feats = self._seq_feats(obs, mask, act, phase)
        _, mu, std = self._forward(feats, self.cov(self.norm.cov(ctx["cov_raw"])))
        nll = gaussian_nll(y, mu, std, mask)
        return {"total": nll, "nll": nll.detach()}

    def observe(self, obs, mask, act, ctx, phase=None):
        y, feats = self._seq_feats(obs, mask, act, phase)
        cov_e = self.cov(self.norm.cov(ctx["cov_raw"]))
        feats = feats[:, -(self.ctx_len - 1):]
        hdn, _, _ = self._forward(feats, cov_e)
        # Same encoding as training: a missing previous observation is zero with indicator 0.
        state = {"feats": feats, "y_prev": y[:, -1], "ind": mask[:, -1], "cov_e": cov_e, "z": hdn[:, -1]}
        if phase is not None:
            state["last_phase"] = phase[:, -1]
        return state

    def rollout_init(self, state, n_samples, generator):
        return {k: expand(v, n_samples) for k, v in state.items() if k != "last_phase"}

    def rollout_step(self, rstate, act, generator, phase=None):
        f = self._feats(rstate["y_prev"], rstate["ind"], act, phase).unsqueeze(1)
        feats = torch.cat([rstate["feats"], f], 1)[:, -self.ctx_len:]
        hdn, mu, std = self._forward(feats, rstate["cov_e"])
        mu, std = mu[:, -1], std[:, -1]
        y = _sample(mu, std, generator)
        return self.norm.obs_inv(y), {**rstate, "feats": feats, "y_prev": y, "ind": torch.ones_like(y),
                                      "z": hdn[:, -1], "mu": self.norm.obs_inv(mu)}

    def latent(self, rstate):
        return rstate["z"]


# ============================================================================ Ensemble

class EnsembleWorldModel(WorldModel):
    """K RSSMs trained jointly (same batches, different initializations).

    In imagination, sample ``s`` follows member ``s % K``; every member is stepped on the same
    actions so ``rstate['unc']`` holds the across-member SD of predicted mean BIS (MOPO penalty).
    """

    family = "ensemble"

    def __init__(self, cfg, norm_stats, member_seed_base: int = 0):
        super().__init__(cfg, norm_stats)
        K = self.mcfg["members"]
        members = []
        for i in range(K):
            torch.manual_seed(member_seed_base + i)
            members.append(RSSMWorldModel(cfg, norm_stats))
        self.members = nn.ModuleList(members)

    def loss(self, batch):
        outs = [m.loss(batch) for m in self.members]
        total = torch.stack([o["total"] for o in outs]).sum()
        return {"total": total, "nll": torch.stack([o["nll"] for o in outs]).mean(),
                "kl": torch.stack([o["kl"] for o in outs]).mean()}

    def observe(self, obs, mask, act, ctx, phase=None):
        state = {"members": [m.observe(obs, mask, act, ctx, phase) for m in self.members]}
        if phase is not None:
            state["last_phase"] = phase[:, -1]
        return state

    def rollout_init(self, state, n_samples, generator):
        B, K = state["members"][0]["h"].shape[0], len(self.members)
        dev = state["members"][0]["h"].device
        assign = (torch.arange(n_samples * B, device=dev) // B) % K
        return {"members": [m.rollout_init(s, n_samples, generator) for m, s in zip(self.members, state["members"])],
                "assign": assign}

    def rollout_step(self, rstate, act, generator, phase=None):
        outs, new = [], []
        for m, rs in zip(self.members, rstate["members"]):
            o, r = m.rollout_step(rs, act, generator, phase)
            outs.append(o), new.append(r)
        Y = torch.stack(outs, 0)  # [K,N,3]
        mus = torch.stack([r["mu"] for r in new], 0)
        idx = rstate["assign"].view(1, -1, 1).expand(1, -1, 3)
        y = Y.gather(0, idx).squeeze(0)
        return y, {"members": new, "assign": rstate["assign"], "unc": mus[..., 0].std(0),
                   "mu": mus.gather(0, idx).squeeze(0)}

    def latent(self, rstate):
        K = len(self.members)
        lat = torch.stack([m.latent(r) for m, r in zip(self.members, rstate["members"])], 0)
        onehot = F.one_hot(rstate["assign"], K).to(lat.dtype)
        sel = (lat * onehot.T.unsqueeze(-1)).sum(0)
        return torch.cat([sel, onehot], -1)


# ============================================================================ Hybrid PK/PD-RSSM

class MonotoneMAP(nn.Module):
    """MAP drop f(c) >= 0, non-decreasing in both normalized effect-site concentrations, f(0) = 0."""

    def __init__(self, hidden: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(2, hidden) * 0.1)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.randn(hidden, 1) * 0.1)

    def forward(self, c):
        w1, w2 = F.softplus(self.w1), F.softplus(self.w2)
        f = lambda x: (torch.tanh(x @ w1 + self.b1) @ w2).squeeze(-1)
        return f(c) - f(torch.zeros_like(c[..., :1]).expand_as(c))


class HybridWorldModel(WorldModel):
    """Doses reach predictions only through the PK block (unless ``residual_sees_dose``).

    y_t = PD(Ce_p, Ce_r; z) + g(h_t, s_t), where g is a residual RSSM whose inputs exclude actions
    and concentrations. z (patient latent) holds log offsets on [C50p, C50r, E0, ke0, MAP0, HR0];
    its encoder sees at most the first ``enc_steps`` steps of the case. Population PK parameters
    stay frozen.
    """

    family = "hybrid"
    Z_C50P, Z_C50R, Z_E0, Z_KE0, Z_MAP0, Z_HR0 = range(6)

    def __init__(self, cfg, norm_stats):
        super().__init__(cfg, norm_stats)
        m = self.mcfg
        self.use_pk = bool(m["use_pk"])
        self.use_z = bool(m["use_patient_latent"])
        self.sees_dose = bool(m["residual_sees_dose"])
        in_dim = (4 if self.uses_phase else 0) + (2 if self.sees_dose else 0)
        self.core = RSSMCore(in_dim, m["deter"], m["stoch"], m["hidden"], m["cov_embed"],
                             min_std=m["min_std"], stochastic=bool(m["stochastic_residual"]))
        self.z_dim = max(6, int(m["z_dim"]))
        self.z_enc = nn.GRU(8, m["enc_hidden"], batch_first=True)
        self.z_head = nn.Linear(m["enc_hidden"], 2 * self.z_dim)
        self.base = mlp(5, m["enc_hidden"], 3, layers=1)  # covariate baselines (normalized units)
        self.map_drop = MonotoneMAP(m["map_hidden"])
        # Start at population values: z = 0 and baselines = training means.
        for lin in (self.z_head, self.base[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    # ---------------------------------------------------------------- patient latent
    def encode_z(self, ctx):
        B = ctx["cov_raw"].shape[0]
        dev, dt = ctx["cov_raw"].device, ctx["enc_obs"].dtype
        zero = torch.zeros(B, self.z_dim, device=dev, dtype=dt)
        if not self.use_z:
            return zero, zero
        y = self.norm.obs(ctx["enc_obs"]) * ctx["enc_mask"]
        x = torch.cat([y, ctx["enc_mask"], self.scaled_act(ctx["enc_act"])], -1)
        out, _ = self.z_enc(x)
        n = ctx["enc_len"].long()
        last = out.gather(1, (n - 1).clamp(min=0).view(B, 1, 1).expand(-1, 1, out.shape[-1])).squeeze(1)
        mean, s = self.z_head(last).chunk(2, -1)
        prior_std = self.mcfg["z_prior_std"]
        std = torch.sigmoid(s) * prior_std + 1e-3
        has = (n > 0).unsqueeze(-1)
        return torch.where(has, mean, zero), torch.where(has, std, torch.full_like(std, prior_std))

    def z_kl(self, mean, std):
        p = self.mcfg["z_prior_std"]
        return (torch.log(p / std) + (std ** 2 + mean ** 2) / (2 * p ** 2) - 0.5).sum(-1).mean()

    # ---------------------------------------------------------------- PK / PD
    def pk_system(self, cov_raw, z, dtype):
        ke0 = torch.exp(z[:, self.Z_KE0]) if self.use_pk else None
        return pkpd.system(cov_raw, ke0, dtype=dtype)

    def pd(self, x, z, cov_raw):
        """Pharmacological prediction [B,3] in physical units."""
        bmu = self.norm.obs_inv(self.base(self.norm.cov(cov_raw)))  # covariate baselines
        map0 = bmu[:, 1] * torch.exp(z[:, self.Z_MAP0])
        hr0 = bmu[:, 2] * torch.exp(z[:, self.Z_HR0])
        if not self.use_pk:
            return torch.stack([bmu[:, 0] * torch.exp(z[:, self.Z_E0]), map0, hr0], -1)
        cep, cer = x[:, pkpd.IDX_CE_P], x[:, pkpd.IDX_CE_R]
        b = pkpd.BOUILLON
        e0 = b["e0"] * torch.exp(z[:, self.Z_E0])
        bis = pkpd.bis_bouillon(cep, cer, b["c50p"] * torch.exp(z[:, self.Z_C50P]),
                                b["c50r"] * torch.exp(z[:, self.Z_C50R]), b["gamma"], b["beta"], e0, e0)
        c = torch.stack([cep / b["c50p"], cer / b["c50r"]], -1)
        mapv = map0 - self.norm.t("obs_sd", x)[1] * self.map_drop(c)
        return torch.stack([bis, mapv, hr0], -1)

    def _x_in(self, act, phase):
        parts = []
        ph = self.phase_in(phase)
        if ph is not None:
            parts.append(ph)
        if self.sees_dose:
            parts.append(self.scaled_act(act))
        return torch.cat(parts, -1) if parts else None

    # ---------------------------------------------------------------- sequence filter
    def _filter(self, obs, mask, act, ctx, phase, z, sample: bool):
        B, T, _ = obs.shape
        cov = ctx["cov_raw"]
        Ad, Bd = self.pk_system(cov, z, obs.dtype)
        weight = cov[:, 3].to(obs.dtype)
        x = ctx["pk0"].to(obs.dtype)
        y = self.norm.obs(obs) * mask
        cov_e = self.core.cov(self.norm.cov(cov))
        h, s = self.core.init(B, obs.device, obs.dtype)
        priors, posts, hs, ss, pds = [], [], [], [], []
        for t in range(T):
            x = pkpd.pk_step(x, pkpd.dose_rates(act[:, t], weight), Ad, Bd)
            pd_n = self.norm.obs(self.pd(x, z, cov))
            h, prior = self.core.img_step(h, s, self._x_in(act[:, t], phase[:, t] if phase is not None else None), cov_e)
            post = self.core.obs_step(h, prior, _enc_input(y[:, t] - pd_n, mask[:, t]), mask[:, t].sum(-1) > 0)
            s = post[0] + post[1] * torch.randn_like(post[0]) if sample else post[0]
            priors.append(prior), posts.append(post), hs.append(h), ss.append(s), pds.append(pd_n)
        return dict(y=y, x=x, Ad=Ad, Bd=Bd, weight=weight, cov_e=cov_e, priors=priors, posts=posts,
                    H=torch.stack(hs, 1), S=torch.stack(ss, 1), PD=torch.stack(pds, 1))

    def loss(self, batch):
        obs, mask, act, ctx, phase = batch_parts(batch)
        zm, zs = self.encode_z(ctx)
        z = zm + zs * torch.randn_like(zs) if self.use_z else zm
        f = self._filter(obs, mask, act, ctx, phase, z, sample=True)
        g_mu, std = self.core.decode(f["H"], f["S"])
        nll = gaussian_nll(f["y"], f["PD"] + g_mu, std, mask)
        kl = torch.stack([self.core.kl(q, p, self.mcfg["kl_balance"], self.mcfg["free_bits"])
                          for q, p in zip(f["posts"], f["priors"])]).mean()
        res_l2 = (g_mu[..., :2] ** 2).mean()  # BIS and MAP; HR is residual-only by design
        zkl = self.z_kl(zm, zs) / obs.shape[1] if self.use_z else torch.zeros((), device=obs.device)
        total = nll + kl + self.mcfg["residual_l2"] * res_l2 + self.mcfg["z_kl_weight"] * zkl
        return {"total": total, "nll": nll.detach(), "kl": kl.detach(), "res_l2": res_l2.detach(), "z_kl": zkl.detach()}

    def observe(self, obs, mask, act, ctx, phase=None):
        z, _ = self.encode_z(ctx)
        f = self._filter(obs, mask, act, ctx, phase, z, sample=False)
        state = {"x": f["x"], "h": f["H"][:, -1], "post_mean": f["posts"][-1][0], "post_std": f["posts"][-1][1],
                 "z": z, "Ad": f["Ad"], "Bd": f["Bd"], "weight": f["weight"], "cov_e": f["cov_e"],
                 "cov_raw": ctx["cov_raw"]}
        if phase is not None:
            state["last_phase"] = phase[:, -1]
        return state

    def rollout_init(self, state, n_samples, generator):
        r = {k: expand(v, n_samples) for k, v in state.items() if k not in ("last_phase", "post_mean", "post_std")}
        r["s"] = _sample(expand(state["post_mean"], n_samples), expand(state["post_std"], n_samples), generator)
        return r

    def residual_step(self, rstate, act, generator, phase=None):
        """Residual RSSM step. ``act`` is used only when residual_sees_dose (E5 control)."""
        h, (pm, ps) = self.core.img_step(rstate["h"], rstate["s"], self._x_in(act, phase), rstate["cov_e"])
        s = _sample(pm, ps, generator)
        g_mu, std = self.core.decode(h, s)
        return h, s, g_mu, std

    def rollout_step(self, rstate, act, generator, phase=None):
        x = pkpd.pk_step(rstate["x"], pkpd.dose_rates(act, rstate["weight"]), rstate["Ad"], rstate["Bd"])
        pd_n = self.norm.obs(self.pd(x, rstate["z"], rstate["cov_raw"]))
        h, s, g_mu, std = self.residual_step(rstate, act, generator, phase)
        y = _sample(pd_n + g_mu, std, generator)
        return self.norm.obs_inv(y), {**rstate, "x": x, "h": h, "s": s, "mu": self.norm.obs_inv(pd_n + g_mu),
                                      "residual": g_mu}

    def latent(self, rstate):
        ce = rstate["x"][:, [pkpd.IDX_CE_P, pkpd.IDX_CE_R]].clamp(min=0)
        return torch.cat([rstate["h"], rstate["s"], torch.log1p(ce), rstate["z"]], -1)


# ============================================================================ factory

MODEL_CLASSES = {
    "GRUWorldModel": GRUWorldModel,
    "TransformerWorldModel": TransformerWorldModel,
    "RSSMWorldModel": RSSMWorldModel,
    "EnsembleWorldModel": EnsembleWorldModel,
    "HybridWorldModel": HybridWorldModel,
    "PKPDReference": PKPDReference,
}


def build_model(cfg: dict, norm_stats: dict, seed: int = 0) -> WorldModel:
    cls = MODEL_CLASSES[cfg["arch"]]
    if cls is EnsembleWorldModel:
        return cls(cfg, norm_stats, member_seed_base=1000 * seed)
    return cls(cfg, norm_stats)


__all__ = ["WorldModel", "RSSMCore", "GRUWorldModel", "TransformerWorldModel", "RSSMWorldModel",
           "EnsembleWorldModel", "HybridWorldModel", "PKPDReference", "MODEL_CLASSES", "build_model",
           "last_valid"]
