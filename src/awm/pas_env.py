"""E6: PAS patients, the hidden stimulation and ground-truth probe responses.

Each synthetic patient is a PAS ``Patient`` with the covariates of one cohort case and random PK/PD
parameters drawn from PAS's inter-patient variability, seeded by the case id so it can be rebuilt
exactly. The patient is stepped every 10 s (PAS ``ts`` = 10 s, exact zero-order-hold discretization).

Observed signals = noise-free PAS output + hidden stimulation + measurement noise:
    BIS_obs = clip(BIS + 10 g s(t) + N(0, 3^2), 0, 100),   MAP_obs = MAP + 10 g s(t) + N(0, 5^2)
where s(t) is the stimulation intensity (0 before incision, 1 during surgery, 2 in bursts) and g a
per-patient gain. s(t) is never written to the processed data; PAS has no heart-rate model, so HR is
recorded as missing.

True probe responses: the patient is rebuilt, fed the recorded doses up to the probe step, then
copied once per arm and run noise-free and without stimulation (both are additive, so they cancel in
arm - baseline). This is the E6 counterpart of the PK/PD reference in E2.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from . import data as D

TS = 10.0                  # seconds per step
STIM_BIS, STIM_MAP = 10.0, 10.0  # additive effect of s(t) = 1 (BIS points, mmHg)
MAP_BASE_MEAN, MAP_BASE_SD = 105.0, 10.0  # awake MAP; PAS's propofol effect alone removes ~30 mmHg
NOISE_BIS, NOISE_MAP = 3.0, 5.0  # PAS default measurement-noise SDs


def _seed(caseid: int, salt: int = 0) -> int:
    return int((int(caseid) * 1_000_003 + salt) % (2**32 - 1))


def make_patient(cov_raw: np.ndarray, caseid: int, random_pkpd: bool = True):
    """PAS patient for one case (cov_raw = age, sex(1=M), height, weight, asa). Rebuilding with the
    same case id gives the same PK/PD parameters.

    The awake MAP is drawn per patient (mean 105 mmHg instead of PAS's fixed 90) so that maintenance MAP
    under clinical propofol doses lands near VitalDB's (~75-85 mmHg); PAS's equations are unchanged."""
    from python_anesthesia_simulator import Patient

    age, sex, height, weight = (float(cov_raw[0]), int(round(float(cov_raw[1]))), float(cov_raw[2]),
                                float(cov_raw[3]))
    map_base = float(np.clip(np.random.default_rng(_seed(caseid, 4)).normal(MAP_BASE_MEAN, MAP_BASE_SD), 80, 140))
    state = np.random.get_state()
    np.random.seed(_seed(caseid))  # PAS draws its random PK/PD parameters from the global generator
    try:
        p = Patient([age, height, weight, sex], map_base=map_base, ts=TS, random_PK=random_pkpd,
                    random_PD=random_pkpd, save_data_bool=False)
    finally:
        np.random.set_state(state)
    return p


def pas_rates(act_phys: np.ndarray, weight: float) -> tuple[float, float]:
    """mg/kg/h propofol, ug/kg/min remifentanil -> PAS inputs (mg/s, ug/s)."""
    return float(act_phys[0]) * weight / 3600.0, float(act_phys[1]) * weight / 60.0


def step(patient, act_phys: np.ndarray, weight: float) -> tuple[float, float]:
    """Advance one 10 s step with the given rates; returns noise-free (BIS, MAP)."""
    up, ur = pas_rates(act_phys, weight)
    bis, _, mapv, _ = patient.one_step(u_propo=up, u_remi=ur, noise=False)
    return float(np.ravel(bis)[0]), float(np.ravel(mapv)[0])


def stimulation(T: int, opstart_step: int, opend_step: int, caseid: int) -> tuple[np.ndarray, float]:
    """Hidden stimulation intensity s[T] (0 / 1 / up to 2 in bursts) and the patient's gain g.

    s ramps to 1 over 1 min after incision, stays until the end of surgery, then decays over 5 min.
    Bursts (on average one per 10 min of surgery, 1-3 min long) add 1. g ~ lognormal(0, 0.3).
    """
    rng = np.random.default_rng(_seed(caseid, 1))
    s = np.zeros(T, np.float64)
    a = int(np.clip(opstart_step, 0, T))
    b = int(np.clip(opend_step if opend_step > opstart_step else T, a, T))
    k = np.arange(T)
    up = np.clip((k - a + 1) / 6.0, 0.0, 1.0)
    down = np.where(k >= b, np.exp(-(k - b) / 30.0), 1.0)
    s[a:] = (up * down)[a:]
    n_steps = b - a
    if n_steps > 0:
        for _ in range(rng.poisson(n_steps / 60.0)):
            t0 = a + int(rng.integers(0, n_steps))
            s[t0: min(T, t0 + int(rng.integers(6, 19)))] += 1.0
    g = float(np.exp(rng.normal(0.0, 0.3)))
    return s, g


def disturbance(s: np.ndarray, g: float) -> tuple[np.ndarray, np.ndarray]:
    return STIM_BIS * g * s, STIM_MAP * g * s


def observe(bis: float, mapv: float, d_bis: float, d_map: float, rng: np.random.Generator) -> tuple[float, float]:
    return (float(np.clip(bis + d_bis + rng.normal(0.0, NOISE_BIS), 0.0, 100.0)),
            float(mapv + d_map + rng.normal(0.0, NOISE_MAP)))


# ============================================================================ ground truth

def _n_jobs(n_jobs: int | None) -> int:
    import os

    if n_jobs is None:
        n_jobs = int(os.environ.get("AWM_PAS_JOBS", "1"))
    return max(1, int(n_jobs))


def _case_payload(c: D.Case) -> dict:
    return {"caseid": c.caseid, "subjectid": c.subjectid, "cov_raw": c.cov_raw, "act": c.act, "obs": c.obs,
            "mask": c.mask, "T": c.T, "opstart": c.opstart_step, "opend": c.opend_step}


class _CaseView:
    """Minimal stand-in for D.Case inside worker processes."""

    def __init__(self, p: dict):
        self.__dict__.update(p)
        self.opstart_step, self.opend_step = p["opstart"], p["opend"]


def _truth_worker(args):
    payloads, probe_rows, arms_cfg, arms, random_pkpd = args
    import torch

    torch.set_num_threads(1)
    cases = {p["caseid"]: _CaseView(p) for p in payloads}
    return _truth_serial(cases, probe_rows, arms_cfg, arms, random_pkpd)


def true_probe_responses(cases: D.CaseSet, probe_states: pd.DataFrame, arms_cfg: dict, arms: list | None = None,
                         random_pkpd: bool = True, n_jobs: int | None = None) -> pd.DataFrame:
    """PAS truth for every probe and arm, in the long format of probes.run_probes (model 'pas_truth').

    ``n_jobs`` > 1 (default: env AWM_PAS_JOBS, else 1) splits the cases over worker processes. Every
    patient is rebuilt from its case id and stepped deterministically, so the result is identical."""
    n_jobs = _n_jobs(n_jobs)
    if n_jobs == 1:
        return _truth_serial(cases, probe_states, arms_cfg, arms, random_pkpd)
    from concurrent.futures import ProcessPoolExecutor

    ids = sorted(probe_states["caseid"].astype(int).unique())
    chunks = [list(x) for x in np.array_split(np.array(ids), min(len(ids), n_jobs * 4)) if len(x)]
    jobs = [([_case_payload(cases[int(i)]) for i in ch], probe_states[probe_states["caseid"].isin(ch)], arms_cfg,
             arms, random_pkpd) for ch in chunks]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        parts = list(ex.map(_truth_worker, jobs))
    return pd.concat(parts, ignore_index=True)  # chunks are in case order and map keeps order = serial order


def _truth_serial(cases, probe_states: pd.DataFrame, arms_cfg: dict, arms: list | None = None,
                  random_pkpd: bool = True) -> pd.DataFrame:
    import torch

    from . import probes as P

    arm_names = arms or list(arms_cfg["arms"])
    H, hist = arms_cfg["horizon_steps"], arms_cfg["history_steps"]
    out = []
    for cid, grp in probe_states.groupby("caseid", sort=True):
        c = cases[int(cid)]
        weight = float(c.cov_raw[3])
        pat = make_patient(c.cov_raw, c.caseid, random_pkpd)
        done = -1  # last step fed to ``pat``
        for _, pr in grp.sort_values("step").iterrows():
            t = int(pr["step"])
            for k in range(done + 1, t + 1):
                step(pat, c.act[k], weight)
            done = t
            base = P.base_rates(torch.as_tensor(c.act[t - hist + 1: t + 1][None]))
            traj = {}
            for arm in [None] + arm_names:
                acts = P.arm_actions(base, None if arm is None else arms_cfg["arms"][arm], H)[0].numpy()
                q = copy.deepcopy(pat)
                traj[arm] = np.array([step(q, acts[h], weight) for h in range(H)])  # [H, 2]
            for arm in arm_names:
                d = traj[arm] - traj[None]
                out.append(pd.DataFrame({
                    "probe_id": pr["probe_id"], "caseid": c.caseid, "subjectid": c.subjectid, "stratum": pr["stratum"],
                    "arm": arm, "step": np.arange(1, H + 1), "d_bis": d[:, 0].astype(np.float32),
                    "d_map": d[:, 1].astype(np.float32), "d_hr": np.zeros(H, np.float32)}))
    df = pd.concat(out, ignore_index=True)
    df.insert(0, "seed", 0)
    df.insert(0, "model", "pas_truth")
    return df


# ============================================================================ E6 phase 2: the true simulator as judge

def true_start_points(cases: D.CaseSet, n: int, history: int, horizon: int, seed: int = 0) -> list:
    """Maintenance start points with ``history`` steps before and ``horizon`` steps after them inside the
    case (so the hidden stimulation is defined for the whole rollout); sampled like policy.sample_start_points."""
    rng = np.random.default_rng(seed)
    cand = []
    for c in cases:
        idx = np.flatnonzero(c.phase[:, 3] > 0.5)
        idx = idx[(idx >= history - 1) & (idx + horizon < c.T)]
        cand += [(c.caseid, int(i)) for i in idx]
    sel = rng.choice(len(cand), size=min(n, len(cand)), replace=len(cand) < n)
    return [cand[i] for i in sorted(sel)]


def _rollout_worker(args):
    payloads, starts, actors, horizon, reward_cfg, yard_stats, clinician = args
    import io

    import torch

    torch.set_num_threads(1)
    actors = torch.load(io.BytesIO(actors), weights_only=False)  # sent as bytes: no shared-memory file handles
    cases = {p["caseid"]: _CaseView(p) for p in payloads}
    return _true_rollouts_serial(cases, starts, actors, horizon, reward_cfg, yard_stats, clinician)


def _true_rollouts_serial(cases, starts, actors: dict, horizon: int, reward_cfg: dict, yard_stats: dict,
                          clinician: bool) -> pd.DataFrame:
    """See :func:`true_policy_rollouts`."""
    import torch

    from .reward import reward

    yard = D.Normalizer(yard_stats)  # one dose scale for every policy (the reward was calibrated on it)
    k = D.FEATURE_STEPS
    hr_mask = np.array([1.0, 1.0, 0.0], np.float32)
    rows = []
    for si, (cid, t) in starts:
        c = cases[int(cid)]
        weight = float(c.cov_raw[3])
        pat = make_patient(c.cov_raw, c.caseid)
        for j in range(t + 1):
            step(pat, c.act[j], weight)
        s, g = stimulation(c.T, c.opstart, c.opend, c.caseid)
        d_bis, d_map = disturbance(s[t + 1: t + 1 + horizon], g)
        cov = torch.as_tensor(c.cov_raw[None], dtype=torch.float32)
        runs = dict(actors)
        if clinician:
            runs["clinician"] = None
        for name, actor in runs.items():
            q = copy.deepcopy(pat)
            rng = np.random.default_rng(_seed(c.caseid, 1000 + t))  # same measurement noise for every policy
            obs_h = c.obs[t - k + 1: t + 1].copy()
            mask_h = c.mask[t - k + 1: t + 1].copy()
            act_h = c.act[t - k + 1: t + 1].copy()
            prev = yard.act(torch.as_tensor(c.act[t][None])).clamp(0, 1)
            ret = ret_obs = 0.0
            bis_l, map_l, ap, ar = [], [], [], []
            for h in range(horizon):
                if actor is None:
                    a_phys = np.maximum(c.act[t + 1 + h], 0.0).astype(np.float32)
                else:
                    f = D.obs_features(torch.as_tensor(obs_h[None]), torch.as_tensor(mask_h[None]),
                                       torch.as_tensor(act_h[None]), cov, actor.norm)
                    a_sc = actor.act(f)
                    a_phys = np.maximum(actor.norm.act_inv(a_sc)[0].numpy(), 0.0).astype(np.float32)
                bis, mapv = step(q, a_phys, weight)
                bis_s = float(np.clip(bis + d_bis[h], 0.0, 100.0))  # the patient's state: drug effect + stimulation
                map_s = float(mapv + d_map[h])
                ob, om = observe(bis, mapv, float(d_bis[h]), float(d_map[h]), rng)
                a_y = yard.act(torch.as_tensor(a_phys[None])).clamp(0, 1)
                ret += float(reward(torch.tensor([[bis_s, map_s, 0.0]]), a_y, prev, reward_cfg))
                ret_obs += float(reward(torch.tensor([[ob, om, 0.0]]), a_y, prev, reward_cfg))
                prev = a_y
                obs_h = np.concatenate([obs_h[1:], np.array([[ob, om, 0.0]], np.float32)])
                mask_h = np.concatenate([mask_h[1:], hr_mask[None]])
                act_h = np.concatenate([act_h[1:], a_phys[None]])
                bis_l.append(bis_s), map_l.append(map_s), ap.append(a_phys[0]), ar.append(a_phys[1])
            bis_a, map_a = np.array(bis_l), np.array(map_l)
            rows.append({"policy": name, "start": si, "caseid": c.caseid, "subjectid": c.subjectid, "step": t,
                         "return": ret, "return_observed": ret_obs, "mean_bis": bis_a.mean(), "mean_map": map_a.mean(),
                         "frac_bis_out": float((np.abs(bis_a - 50.0) > 10.0).mean()),
                         "frac_map_low": float((map_a < 65.0).mean()),
                         "mean_prop": float(np.mean(ap)), "mean_remi": float(np.mean(ar))})
    return pd.DataFrame(rows)


def true_policy_rollouts(cases: D.CaseSet, start_points: list, actors: dict, horizon: int = 180,
                         reward_cfg: dict | None = None, yard_stats: dict | None = None, clinician: bool = True,
                         n_jobs: int | None = None) -> pd.DataFrame:
    """E6 phase 2: run each policy in closed loop on the **true** PAS patient, from real start histories.

    For each start (case, step t) the patient is rebuilt and fed the recorded doses up to t. The policy
    then doses for ``horizon`` steps, reading the usual features (last 6 observations and doses,
    covariates). Its observations are the PAS output + hidden stimulation + measurement noise (the same
    noise for every policy), with HR missing as in the data. The reward is scored on the patient's state
    (PAS output + stimulation, no measurement noise; ``return``) and, for reference, on the noisy
    observations (``return_observed``). Dose penalties use one common scale (``yard_stats``, default the
    real-data norm stats on which the reward was calibrated). ``clinician`` adds the recorded doses.
    Actors run deterministically on CPU. Returns one row per policy and start.
    """
    from .reward import load_reward_config

    reward_cfg = reward_cfg or load_reward_config()
    yard_stats = yard_stats or D.load_norm_stats(None)
    actors = {k: copy.deepcopy(a).cpu().eval() for k, a in actors.items()}
    starts = list(enumerate(start_points))
    n_jobs = _n_jobs(n_jobs)
    if n_jobs == 1:
        ids = sorted({int(cid) for _, (cid, _) in starts})
        cv = {i: _CaseView(_case_payload(cases[i])) for i in ids}
        return _true_rollouts_serial(cv, starts, actors, horizon, reward_cfg, yard_stats, clinician)
    from concurrent.futures import ProcessPoolExecutor

    import io

    import torch

    buf = io.BytesIO()
    torch.save(actors, buf)
    blob = buf.getvalue()
    chunks = [list(x) for x in np.array_split(np.arange(len(starts)), min(len(starts), n_jobs * 3)) if len(x)]
    jobs = []
    for ch in chunks:
        st = [starts[i] for i in ch]
        ids = sorted({int(cid) for _, (cid, _) in st})
        jobs.append(([_case_payload(cases[i]) for i in ids], st, blob, horizon, reward_cfg, yard_stats, clinician))
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        parts = list(ex.map(_rollout_worker, jobs))
    return pd.concat(parts, ignore_index=True)
