"""Processed-data loading, datasets and model-agnostic features.

Conventions used throughout ``awm``:

* Step ``k`` is a 10 s bin. ``obs[k]`` is the median observation in the bin and ``act[k]`` the drug
  delivered in it, so ``obs[k]`` may depend on ``act[:k+1]``. ``observe`` filters ``obs/act[0..t]`` and
  ``imagine`` takes ``act[t+1..t+H]`` and predicts ``obs[t+1..t+H]``.
* World-model interfaces use **physical units**: BIS, MAP (mmHg), HR (bpm); propofol mg/kg/h and
  remifentanil ug/kg/min. Models normalize internally with the training-split statistics.
* Policies act in **scaled units** in [0, 1] (rate / training 99.5th percentile).
* Pump ``_CE``/``_CP`` tracks are only reachable through :func:`load_pump_ce` (rule 6).
"""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import utils

OBS = ["bis", "map", "hr"]
MASK = ["m_bis", "m_map", "m_hr"]
ACT = ["prop_mgkgh", "remi_ugkgmin"]
PHASE = ["t_since_anestart", "post_incision", "t_since_opstart", "maintenance"]
COV = ["age", "sex", "height", "weight", "asa"]  # sex: 1 = male, 0 = female
DT_MIN = 10.0 / 60.0
FEATURE_STEPS = 6  # obs_features: last 6 steps (1 min)
N_PK_STATES = 11   # pkpd.N_STATES (6 propofol + 5 remifentanil)


# ============================================================================ files

def _dir(data_version: str | None) -> Path:
    d = utils.data_dir(data_version)
    if not (d / "manifest.json").exists():
        raise FileNotFoundError(f"No processed data in {d}. Run: python scripts/preprocess.py --config configs/data.yaml")
    return d


@functools.lru_cache(maxsize=4)
def load_manifest(data_version: str | None = None) -> dict:
    with open(_dir(data_version) / "manifest.json", encoding="utf-8") as f:
        man = json.load(f)
    if data_version is not None and not utils.is_semisynth(data_version) and man["data_version"] != data_version:
        raise ValueError(f"Requested data version {data_version!r} but {_dir(data_version)} holds {man['data_version']!r}")
    return man


def current_version(data_version: str | None = None) -> str:
    return data_version if utils.is_semisynth(data_version) else load_manifest(data_version)["data_version"]


def load_cohort(data_version: str | None = None) -> pd.DataFrame:
    load_manifest(data_version)
    return pd.read_parquet(_dir(data_version) / "cohort.parquet")


@functools.lru_cache(maxsize=4)
def _load_timeseries_cached(data_version: str | None) -> pd.DataFrame:
    return pd.read_parquet(_dir(data_version) / "timeseries.parquet")


def load_timeseries(data_version: str | None = None) -> pd.DataFrame:
    load_manifest(data_version)
    return _load_timeseries_cached(data_version)


def load_norm_stats(data_version: str | None = None) -> dict:
    with open(_dir(data_version) / "norm_stats.json", encoding="utf-8") as f:
        return json.load(f)


def load_pump_ce(data_version: str | None = None) -> pd.DataFrame:
    """Pump-model Cp/Ce. For validating pkpd.py ONLY; never a model, policy or feature input."""
    return pd.read_parquet(_dir(data_version) / "pump_ce.parquet")


def _check_split(name: str, final: bool) -> None:
    if name not in ("train", "val", "test"):
        raise ValueError(f"unknown split {name!r}")
    if name == "test" and not final:
        raise PermissionError("The test split is locked. Use load_split('test', final=True) only for the final run.")


def load_anchors(split: str, final: bool = False, data_version: str | None = None) -> pd.DataFrame:
    _check_split(split, final)
    a = pd.read_parquet(_dir(data_version) / "anchors_e1.parquet")
    return a[a["split"] == split].reset_index(drop=True)


def load_probe_states(split: str, final: bool = False, data_version: str | None = None) -> pd.DataFrame:
    _check_split(split, final)
    p = pd.read_parquet(_dir(data_version) / "probe_states.parquet")
    return p[p["split"] == split].reset_index(drop=True)


# ============================================================================ normalization

class Normalizer:
    """Training-split statistics in tensor form."""

    def __init__(self, stats: dict):
        self.stats = stats
        self.obs_mean = np.array([stats["obs"][o]["mean"] for o in OBS], dtype=np.float32)
        self.obs_sd = np.array([stats["obs"][o]["sd"] for o in OBS], dtype=np.float32)
        self.act_scale = np.array([stats["act_scale"][a] for a in ACT], dtype=np.float32)
        c = stats["cov"]
        self.cov_mean = np.array([c["age"]["mean"], 0.5, c["height"]["mean"], c["weight"]["mean"], c["asa"]["mean"]], dtype=np.float32)
        self.cov_sd = np.array([c["age"]["sd"], 0.5, c["height"]["sd"], c["weight"]["sd"], c["asa"]["sd"]], dtype=np.float32)

    def t(self, name: str, like: torch.Tensor) -> torch.Tensor:
        # Cached per dtype/device: a fresh CPU->GPU copy on every call stalls the GPU in rollouts.
        key = (name, like.dtype, like.device)
        cache = self.__dict__.setdefault("_tcache", {})
        if key not in cache:
            cache[key] = torch.as_tensor(getattr(self, name), dtype=like.dtype, device=like.device)
        return cache[key]

    def obs(self, x):
        return (x - self.t("obs_mean", x)) / self.t("obs_sd", x)

    def obs_inv(self, z):
        return z * self.t("obs_sd", z) + self.t("obs_mean", z)

    def act(self, a):
        return a / self.t("act_scale", a)

    def act_inv(self, u):
        return u * self.t("act_scale", u)

    def cov(self, c):
        return (c - self.t("cov_mean", c)) / self.t("cov_sd", c)


def phase_features(phase: torch.Tensor) -> torch.Tensor:
    """Scale raw phase columns (minutes, flags) for network input: hours and flags."""
    key = (phase.dtype, phase.device)
    if key not in _PHASE_SCALE:
        _PHASE_SCALE[key] = torch.tensor([1 / 60.0, 1.0, 1 / 60.0, 1.0], dtype=phase.dtype, device=phase.device)
    return phase * _PHASE_SCALE[key]


_PHASE_SCALE: dict = {}


def extrapolate_phase(last_phase: torch.Tensor, horizon: int) -> torch.Tensor:
    """Future phase features without future knowledge: clocks advance, flags stay as they are."""
    k = torch.arange(1, horizon + 1, device=last_phase.device, dtype=last_phase.dtype)[None, :] * DT_MIN
    out = last_phase[:, None, :].repeat(1, horizon, 1)
    out[..., 0] = last_phase[:, None, 0] + k
    out[..., 2] = torch.where(last_phase[:, None, 1] > 0.5, last_phase[:, None, 2] + k, last_phase[:, None, 2])
    return out


# ============================================================================ cases

@dataclass
class Case:
    caseid: int
    subjectid: int
    split: str
    obs: np.ndarray        # [T,3] physical units, 0 where missing
    mask: np.ndarray       # [T,3] 1 = observed
    act: np.ndarray        # [T,2] mg/kg/h, ug/kg/min
    phase: np.ndarray      # [T,4]
    cov_raw: np.ndarray    # [5] age, sex(1=M), height, weight, asa
    opstart_step: int
    opend_step: int
    map_source: str
    pk: np.ndarray | None = None   # [T,11] population PK state at the end of each step

    @property
    def T(self) -> int:
        return len(self.obs)


@dataclass
class CaseSet:
    cases: list[Case]
    norm: Normalizer
    split: str
    data_version: str
    by_id: dict = field(default_factory=dict)

    def __post_init__(self):
        self.by_id = {c.caseid: c for c in self.cases}

    def __len__(self):
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)

    def __getitem__(self, caseid: int) -> Case:
        return self.by_id[caseid]

    def subset(self, caseids) -> "CaseSet":
        ids = set(int(c) for c in caseids)
        return CaseSet([c for c in self.cases if c.caseid in ids], self.norm, self.split, self.data_version)


def cov_vector(row: pd.Series) -> np.ndarray:
    sex = 1.0 if str(row["sex"]).upper().startswith("M") else 0.0
    return np.array([row["age"], sex, row["height"], row["weight"], row["asa"]], dtype=np.float32)


def load_split(name: str, final: bool = False, data_version: str | None = None,
               limit: int | None = None, with_pk: bool = True) -> CaseSet:
    """Cases of one split. ``test`` requires ``final=True`` (rule 5)."""
    _check_split(name, final)
    cohort = load_cohort(data_version)
    cohort = cohort[cohort["split"] == name].sort_values("caseid")
    if limit:
        cohort = cohort.head(limit)
    ts = load_timeseries(data_version)
    ts = ts[ts["caseid"].isin(set(cohort["caseid"]))]
    groups = {cid: g for cid, g in ts.groupby("caseid", sort=True)}
    cases = []
    dt = 10.0
    for _, r in cohort.iterrows():
        g = groups[r["caseid"]].sort_values("step")
        obs = g[OBS].to_numpy(dtype=np.float32)
        mask = g[MASK].to_numpy(dtype=np.float32)
        obs = np.where(mask > 0, np.nan_to_num(obs), 0.0).astype(np.float32)
        cases.append(Case(
            caseid=int(r["caseid"]), subjectid=int(r["subjectid"]), split=name, obs=obs, mask=mask,
            act=np.nan_to_num(g[ACT].to_numpy(dtype=np.float32)),
            phase=g[PHASE].to_numpy(dtype=np.float32), cov_raw=cov_vector(r),
            opstart_step=int(np.floor((r["opstart"] - r["crop_start_s"]) / dt)),
            opend_step=int(np.floor((r["opend"] - r["crop_start_s"]) / dt)),
            map_source=str(r["map_source"]),
        ))
    cs = CaseSet(cases, Normalizer(load_norm_stats(data_version)), name, current_version(data_version))
    if with_pk:
        attach_population_pk(cs)
    return cs


def attach_population_pk(cs: CaseSet) -> None:
    """Population (Schnider/Minto) PK states from case start; used as the hybrid's and reference's
    PK initial condition at any window start. Computed from doses only."""
    from .pkpd import simulate_population_states

    if not cs.cases:
        return
    T = max(c.T for c in cs.cases)
    act = np.zeros((len(cs), T, 2), dtype=np.float32)
    for i, c in enumerate(cs.cases):
        act[i, : c.T] = c.act
    cov = np.stack([c.cov_raw for c in cs.cases])
    states = simulate_population_states(torch.from_numpy(cov), torch.from_numpy(act)).numpy()
    for i, c in enumerate(cs.cases):
        c.pk = states[i, : c.T]


# ============================================================================ batches

def _context(case: Case, start: int, end: int, enc_steps: int) -> dict:
    """Static context for a window covering steps [start, end)."""
    pk0 = case.pk[start - 1] if (case.pk is not None and start > 0) else np.zeros(N_PK_STATES, dtype=np.float32)
    n_enc = min(enc_steps, end)
    enc_obs = np.zeros((enc_steps, 3), np.float32)
    enc_mask = np.zeros((enc_steps, 3), np.float32)
    enc_act = np.zeros((enc_steps, 2), np.float32)
    enc_obs[:n_enc] = case.obs[:n_enc]
    enc_mask[:n_enc] = case.mask[:n_enc]
    enc_act[:n_enc] = case.act[:n_enc]
    return {"cov_raw": case.cov_raw, "pk0": pk0.astype(np.float32), "enc_obs": enc_obs, "enc_mask": enc_mask,
            "enc_act": enc_act, "enc_len": np.float32(n_enc)}


class SequenceDataset(Dataset):
    """Training windows (default 96 steps, stride 48) in physical units."""

    def __init__(self, cases: CaseSet, seq_len: int = 96, stride: int = 48, enc_steps: int = 120):
        self.cases = cases
        self.seq_len, self.enc_steps = seq_len, enc_steps
        self.index = []
        for ci, c in enumerate(cases.cases):
            if c.T < seq_len:
                continue
            starts = list(range(0, c.T - seq_len + 1, stride))
            if starts[-1] != c.T - seq_len:
                starts.append(c.T - seq_len)
            self.index += [(ci, s) for s in starts]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, s = self.index[i]
        c = self.cases.cases[ci]
        e = s + self.seq_len
        item = {"obs": c.obs[s:e], "mask": c.mask[s:e], "act": c.act[s:e], "phase": c.phase[s:e]}
        item.update(_context(c, s, e, self.enc_steps))
        return {k: torch.as_tensor(v) for k, v in item.items()}


def window_batch(cases: CaseSet, points: pd.DataFrame | list, history: int, horizon: int = 0,
                 enc_steps: int = 120, device: torch.device | str = "cpu") -> dict:
    """Batch of (history, future) windows ending at ``points`` (columns caseid, step).

    History covers steps [step-history+1, step]; the future covers [step+1, step+horizon]
    (zero-padded and masked beyond the case end).
    """
    if isinstance(points, pd.DataFrame):
        points = list(zip(points["caseid"].astype(int), points["step"].astype(int)))
    B = len(points)
    out = {k: np.zeros((B, history, d), np.float32) for k, d in [("obs", 3), ("mask", 3), ("act", 2), ("phase", 4)]}
    fut = {k: np.zeros((B, horizon, d), np.float32) for k, d in [("f_obs", 3), ("f_mask", 3), ("f_act", 2), ("f_phase", 4)]}
    ctx_list = []
    for b, (cid, t) in enumerate(points):
        c = cases[cid]
        s = t - history + 1
        if s < 0:
            raise ValueError(f"case {cid} step {t}: needs {history} steps of history")
        for k in ("obs", "mask", "act", "phase"):
            out[k][b] = getattr(c, k)[s: t + 1]
        e = min(c.T, t + 1 + horizon)
        n = e - (t + 1)
        if horizon and n > 0:
            fut["f_obs"][b, :n] = c.obs[t + 1: e]
            fut["f_mask"][b, :n] = c.mask[t + 1: e]
            fut["f_act"][b, :n] = c.act[t + 1: e]
            fut["f_phase"][b, :n] = c.phase[t + 1: e]
        ctx_list.append(_context(c, s, t + 1, enc_steps))
    batch = {k: torch.as_tensor(v, device=device) for k, v in {**out, **fut}.items()}
    batch["ctx"] = {k: torch.as_tensor(np.stack([cx[k] for cx in ctx_list]), device=device) for k in ctx_list[0]}
    batch["caseid"] = np.array([p[0] for p in points])
    batch["step"] = np.array([p[1] for p in points])
    batch["subjectid"] = np.array([cases[p[0]].subjectid for p in points])
    return batch


def collate_to(batch: dict, device) -> tuple:
    """SequenceDataset batch -> (obs, mask, act, ctx, phase) on device."""
    ctx_keys = ["cov_raw", "pk0", "enc_obs", "enc_mask", "enc_act", "enc_len"]
    ctx = {k: batch[k].to(device) for k in ctx_keys}
    return batch["obs"].to(device), batch["mask"].to(device), batch["act"].to(device), ctx, batch["phase"].to(device)


def index_ctx(ctx: dict, idx) -> dict:
    return {k: v[idx] for k, v in ctx.items()}


# ============================================================================ policy features

def obs_features(obs_hist: torch.Tensor, mask_hist: torch.Tensor, act_hist: torch.Tensor,
                 cov_raw: torch.Tensor, norm: Normalizer) -> torch.Tensor:
    """Model-agnostic policy input, identical in imagination, on real data and for baselines.

    Last 6 steps of BIS, MAP, HR (normalized; missing values carried forward within the window,
    else 0), last 6 actions (scaled), and normalized covariates, flattened: [N, 6*3 + 6*2 + 5].
    """
    o = obs_hist[:, -FEATURE_STEPS:]
    m = mask_hist[:, -FEATURE_STEPS:]
    a = act_hist[:, -FEATURE_STEPS:]
    z = norm.obs(o) * m
    if (m < 1).any():
        filled = []
        last = torch.zeros_like(z[:, 0])
        has = torch.zeros_like(m[:, 0])
        for k in range(z.shape[1]):
            last = torch.where(m[:, k] > 0, z[:, k], last)
            has = torch.maximum(has, m[:, k])
            filled.append(last * has)
        z = torch.stack(filled, 1)
    u = norm.act(a)
    return torch.cat([z.flatten(1), u.flatten(1), norm.cov(cov_raw)], dim=-1)


FEATURE_DIM = FEATURE_STEPS * 3 + FEATURE_STEPS * 2 + len(COV)
