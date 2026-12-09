"""Batched, differentiable PK/PD in PyTorch, ported from the Python Anesthesia Simulator (PAS 1.0.0).

Sources (PAS files ported line by line, see tests/test_pkpd.py for the equivalence check):

* ``pk_models.CompartmentModel``: Schnider (propofol) and Minto (remifentanil) covariate equations,
  concentration-state matrices, Jeleazcov MAP effect sites for propofol (ke 0.054, 0.0695 /min)
  and the Standing MAP effect site for remifentanil (ke 0.81 /min).
* ``simulator.Patient``: James lean body mass.
* ``pd_models.BIS_model``: Bouillon 2004 response surface.
* ``pd_models.Hemo_PD_model.compute_hemo``: propofol and remifentanil MAP effects.

State vector (11): propofol [C1, C2, C3, Ce_BIS, Ce_MAP1, Ce_MAP2] then remifentanil
[C1, C2, C3, Ce_BIS, Ce_MAP]. Units: mg/s and ug/s in; ug/mL (propofol) and ng/mL (remifentanil) out.
Discretization: exact zero-order hold over 10 s with ``torch.linalg.matrix_exp`` (same as PAS's
``control.ss.sample(ts)``).
"""
from __future__ import annotations

import torch

from .base import WorldModel, expand, last_valid

DT_S = 10.0
N_PROP, N_REMI = 6, 5
N_STATES = N_PROP + N_REMI
IDX_CE_P, IDX_CE_R = 3, N_PROP + 3
IDX_MAP_P = (4, 5)
IDX_MAP_R = N_PROP + 4

BOUILLON = {"c50p": 4.47, "c50r": 19.3, "gamma": 1.43, "beta": 0.0, "e0": 97.4, "emax": 97.4}
HEMO = {  # PAS Hemo_PD_model defaults (no norepinephrine)
    "emax_propo_SAP": 54.8, "emax_propo_DAP": 18.1,
    "c50_propo_map_1": 1.96, "gamma_propo_map_1": 4.77,
    "c50_propo_map_2": 2.20, "gamma_propo_map_2": 8.49,
    "c50_remi_map": 17.1, "gamma_remi_map": 4.56,
    "map_base": 90.0,
}
KE_MAP_P = (0.054, 0.0695)
KE_MAP_R = 0.81


# ============================================================================ covariates -> parameters

def lbm_james(weight, height, sex):
    """sex: 1 = male, 0 = female (PAS ``gender``)."""
    male = 1.1 * weight - 128 * (weight / height) ** 2
    female = 1.07 * weight - 148 * (weight / height) ** 2
    return torch.where(sex > 0.5, male, female)


def schnider(age, height, weight, lbm) -> dict:
    return {
        "cl1": 1.89 + 0.0456 * (weight - 77) - 0.0681 * (lbm - 59) + 0.0264 * (height - 177),
        "cl2": 1.29 - 0.024 * (age - 53),
        "cl3": torch.full_like(age, 0.836),
        "v1": torch.full_like(age, 4.27),
        "v2": 18.9 - 0.391 * (age - 53),
        "v3": torch.full_like(age, 238.0),
        "ke0": torch.full_like(age, 0.456),
    }


def minto(age, lbm) -> dict:
    return {
        "cl1": 2.6 - 0.0162 * (age - 40) + 0.0191 * (lbm - 55),
        "cl2": 2.05 - 0.0301 * (age - 40),
        "cl3": 0.076 - 0.00113 * (age - 40),
        "v1": 5.1 - 0.0201 * (age - 40) + 0.072 * (lbm - 55),
        "v2": 9.82 - 0.0811 * (age - 40) + 0.108 * (lbm - 55),
        "v3": torch.full_like(age, 5.42),
        "ke0": 0.595 - 0.007 * (age - 40),
    }


def _mammillary(p: dict, extra_ke: list) -> tuple[torch.Tensor, torch.Tensor]:
    """PAS concentration-state matrices in 1/s for one drug. Returns A [B,n,n], b [B,n]."""
    k10, k12, k13 = p["cl1"] / p["v1"], p["cl2"] / p["v1"], p["cl3"] / p["v1"]
    k21, k31 = p["cl2"] / p["v2"], p["cl3"] / p["v3"]
    B = k10.shape[0]
    n = 4 + len(extra_ke)
    A = torch.zeros(B, n, n, dtype=k10.dtype, device=k10.device)
    A[:, 0, 0] = -(k10 + k12 + k13)
    A[:, 0, 1] = k12
    A[:, 0, 2] = k13
    A[:, 1, 0] = k21
    A[:, 1, 1] = -k21
    A[:, 2, 0] = k31
    A[:, 2, 2] = -k31
    A[:, 3, 0] = p["ke0"]
    A[:, 3, 3] = -p["ke0"]
    for j, ke in enumerate(extra_ke):
        A[:, 4 + j, 0] = ke
        A[:, 4 + j, 4 + j] = -ke
    b = torch.zeros(B, n, dtype=k10.dtype, device=k10.device)
    b[:, 0] = 1.0 / p["v1"]
    return A / 60.0, b


def continuous_system(cov_raw: torch.Tensor, ke0_scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-diagonal continuous system for both drugs. cov_raw [B,5] = age, sex, height, weight, asa.

    ``ke0_scale`` ([B] or [B,2]) multiplies the BIS effect-site rate constants (hybrid patient latent).
    Returns A [B,11,11] (1/s) and Bm [B,11,2] (1/L).
    """
    cov = cov_raw.to(torch.float64)
    age, sex, height, weight = cov[:, 0], cov[:, 1], cov[:, 2], cov[:, 3]
    lbm = lbm_james(weight, height, sex)
    pp, pr = schnider(age, height, weight, lbm), minto(age, lbm)
    if ke0_scale is not None:
        ks = ke0_scale.to(torch.float64)
        ks = ks.unsqueeze(-1).expand(-1, 2) if ks.dim() == 1 else ks
        pp = {**pp, "ke0": pp["ke0"] * ks[:, 0]}
        pr = {**pr, "ke0": pr["ke0"] * ks[:, 1]}
    Ap, bp = _mammillary(pp, [KE_MAP_P[0], KE_MAP_P[1]])
    Ar, br = _mammillary(pr, [KE_MAP_R])
    Bn = cov.shape[0]
    A = torch.zeros(Bn, N_STATES, N_STATES, dtype=torch.float64, device=cov.device)
    A[:, :N_PROP, :N_PROP] = Ap
    A[:, N_PROP:, N_PROP:] = Ar
    Bm = torch.zeros(Bn, N_STATES, 2, dtype=torch.float64, device=cov.device)
    Bm[:, :N_PROP, 0] = bp
    Bm[:, N_PROP:, 1] = br
    return A, Bm


def discretize(A: torch.Tensor, Bm: torch.Tensor, dt: float = DT_S) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-order hold: exp([[A, B], [0, 0]] dt) = [[Ad, Bd], [0, I]]."""
    Bn, n, m = Bm.shape
    M = torch.zeros(Bn, n + m, n + m, dtype=A.dtype, device=A.device)
    M[:, :n, :n] = A * dt
    M[:, :n, n:] = Bm * dt
    E = torch.linalg.matrix_exp(M)
    return E[:, :n, :n], E[:, :n, n:]


def system(cov_raw: torch.Tensor, ke0_scale: torch.Tensor | None = None, dt: float = DT_S,
           dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    Ad, Bd = discretize(*continuous_system(cov_raw, ke0_scale), dt=dt)
    return Ad.to(dtype), Bd.to(dtype)


# ============================================================================ simulation

def dose_rates(act: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """[...,2] mg/kg/h and ug/kg/min -> mg/s and ug/s. ``weight`` broadcasts against act[..., 0]."""
    w = weight.unsqueeze(-1)
    key = (act.dtype, act.device)
    if key not in _RATE_UNITS:  # cached: avoid a CPU->GPU copy on every rollout step
        _RATE_UNITS[key] = torch.tensor([1.0 / 3600.0, 1.0 / 60.0], dtype=act.dtype, device=act.device)
    return act * w * _RATE_UNITS[key]


_RATE_UNITS: dict = {}


def pk_step(x: torch.Tensor, u: torch.Tensor, Ad: torch.Tensor, Bd: torch.Tensor) -> torch.Tensor:
    """x [B,11], u [B,2] (mg/s, ug/s) -> next state."""
    return torch.einsum("bij,bj->bi", Ad, x) + torch.einsum("bij,bj->bi", Bd, u)


def simulate(x0: torch.Tensor, u: torch.Tensor, Ad: torch.Tensor, Bd: torch.Tensor) -> torch.Tensor:
    """x0 [B,11], u [B,T,2] -> states at the end of each step [B,T,11]."""
    xs, x = [], x0
    for t in range(u.shape[1]):
        x = pk_step(x, u[:, t], Ad, Bd)
        xs.append(x)
    return torch.stack(xs, 1)


@torch.no_grad()
def simulate_population_states(cov_raw: torch.Tensor, act: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Population PK states from zero for [N,T,2] physical-unit doses (float64 internally)."""
    out = []
    for i in range(0, cov_raw.shape[0], chunk):
        cov = cov_raw[i:i + chunk]
        Ad, Bd = system(cov, dtype=torch.float64)
        u = dose_rates(act[i:i + chunk].to(torch.float64), cov[:, 3].to(torch.float64).unsqueeze(-1))
        x0 = torch.zeros(cov.shape[0], N_STATES, dtype=torch.float64)
        out.append(simulate(x0, u, Ad, Bd).to(torch.float32))
    return torch.cat(out, 0)


def effect_site(act: torch.Tensor, cov_raw: torch.Tensor, x0: torch.Tensor | None = None,
                ke0_scale: torch.Tensor | None = None) -> torch.Tensor:
    """Effect-site concentrations [B,T,2] (propofol ug/mL, remifentanil ng/mL) for doses [B,T,2]."""
    Ad, Bd = system(cov_raw, ke0_scale, dtype=act.dtype)
    if x0 is None:
        x0 = torch.zeros(act.shape[0], N_STATES, dtype=act.dtype, device=act.device)
    x = simulate(x0, dose_rates(act, cov_raw[:, 3].to(act.dtype).unsqueeze(-1)), Ad, Bd)
    return x[..., [IDX_CE_P, IDX_CE_R]]


# ============================================================================ PD

def bis_bouillon(cep, cer, c50p=BOUILLON["c50p"], c50r=BOUILLON["c50r"], gamma=BOUILLON["gamma"],
                 beta=BOUILLON["beta"], e0=BOUILLON["e0"], emax=BOUILLON["emax"]):
    """PAS BIS_model.compute_bis (Bouillon 2004 response surface)."""
    cep = cep.clamp(min=0.0)
    cer = cer.clamp(min=0.0)
    up = cep / c50p
    ur = cer / c50r
    phi = up / (up + ur + 1e-6)
    u50 = 1 - beta * (phi - phi ** 2)
    i = (up + ur) / u50
    ig = i.clamp(min=1e-12) ** gamma
    return e0 - emax * ig / (1 + ig)


def _fsig(x, c50, gam):
    xg = x.clamp(min=0.0) ** gam
    return xg / (c50 ** gam + xg)


def map_pas(x: torch.Tensor, map_base: float | torch.Tensor = HEMO["map_base"]) -> torch.Tensor:
    """PAS Hemo_PD_model.compute_hemo MAP (no norepinephrine) from the 11-dim state."""
    h = HEMO
    c1, c2 = x[..., IDX_MAP_P[0]].clamp(min=0.0), x[..., IDX_MAP_P[1]].clamp(min=0.0)
    u_propo = (c1 / h["c50_propo_map_1"]) ** h["gamma_propo_map_1"] + (c2 / h["c50_propo_map_2"]) ** h["gamma_propo_map_2"]
    map_propo = -(h["emax_propo_DAP"] + (h["emax_propo_SAP"] + h["emax_propo_DAP"]) / 3) * u_propo / (1 + u_propo)
    map_remi = -map_base * _fsig(x[..., IDX_MAP_R], h["c50_remi_map"], h["gamma_remi_map"])
    return map_base + map_propo + map_remi


# ============================================================================ reference world model

class PKPDReference(WorldModel):
    """Pharmacology-only world model (population Schnider/Minto/Bouillon + PAS hemodynamics).

    Initialized by replaying the case's real dose history: the PK state enters through
    ``ctx['pk0']`` (population state before the window, computed from doses) and is propagated
    through the history window. Predictions are anchored to the last observed value of each signal:
    ``y(t) = y_obs(t0) + PD(x_t) - PD(x_t0)``; HR is held at its last value. Deterministic.
    """

    family = "pkpd"
    trainable = False

    def observe(self, obs, mask, act, ctx, phase=None) -> dict:
        cov = ctx["cov_raw"]
        Ad, Bd = system(cov, dtype=obs.dtype)
        weight = cov[:, 3].to(obs.dtype)
        x = ctx["pk0"].to(obs.dtype)
        u = dose_rates(act, weight.unsqueeze(-1))
        for t in range(act.shape[1]):
            x = pk_step(x, u[:, t], Ad, Bd)
        default = self.norm.t("obs_mean", obs)
        last = last_valid(obs, mask, default)
        pd0 = torch.stack([bis_bouillon(x[:, IDX_CE_P], x[:, IDX_CE_R]), map_pas(x)], -1)
        state = {"x": x, "last": last, "pd0": pd0, "Ad": Ad, "Bd": Bd, "weight": weight}
        if phase is not None:
            state["last_phase"] = phase[:, -1]
        return state

    def rollout_init(self, state, n_samples, generator):
        return {k: expand(v, n_samples) for k, v in state.items() if k != "last_phase"}

    def rollout_step(self, rstate, act, generator, phase=None):
        u = dose_rates(act, rstate["weight"])
        x = pk_step(rstate["x"], u, rstate["Ad"], rstate["Bd"])
        pd = torch.stack([bis_bouillon(x[:, IDX_CE_P], x[:, IDX_CE_R]), map_pas(x)], -1)
        last = rstate["last"]
        bis = (last[:, 0] + pd[:, 0] - rstate["pd0"][:, 0]).clamp(0.0, 100.0)
        mapv = last[:, 1] + pd[:, 1] - rstate["pd0"][:, 1]
        obs = torch.stack([bis, mapv, last[:, 2]], -1)
        return obs, {**rstate, "x": x}

    def latent(self, rstate):
        x = rstate["x"]
        return torch.cat([torch.log1p(x[:, [IDX_CE_P, IDX_CE_R, 0, N_PROP]].clamp(min=0)),
                          self.norm.obs(rstate["last"])], -1)

    def loss(self, batch):
        raise RuntimeError("PKPDReference is not trained")
