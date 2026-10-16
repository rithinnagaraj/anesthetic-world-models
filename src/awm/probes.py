"""Intervention probe suite (E2): arms, common-random-number probing and scoring.

Response = intervention-arm prediction minus baseline-arm prediction (baseline = current infusion
rates held for 15 min), both imagined from the same filtered state with the same seed and averaged
over samples. "Current rate" is the median of the last minute of delivered doses (a bolus in the
probe bin would otherwise inflate it).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau

from . import data as D
from . import utils

BOLUS_STEP_FACTOR = 3600.0 / 10.0  # mg/kg delivered in one 10 s bin -> mg/kg/h


def load_arms(path=None) -> dict:
    """Frozen probe definitions (configs/probes.yaml)."""
    p = path or utils.configs_dir() / "probes.yaml"
    return utils.load_yaml(p)


def base_rates(hist_act: torch.Tensor, window: int = 6) -> torch.Tensor:
    """[B,T,2] -> [B,2] median of the last ``window`` steps."""
    return hist_act[:, -window:].median(dim=1).values


def arm_actions(base: torch.Tensor, spec: dict | None, horizon: int) -> torch.Tensor:
    """Physical future actions [B,H,2] for one arm (``None`` = baseline)."""
    a = base[:, None, :].repeat(1, horizon, 1).clone()
    if spec is None:
        return a
    for j, drug in enumerate(("prop", "remi")):
        d = spec.get(drug, {})
        if "mult" in d:
            a[..., j] = a[..., j] * float(d["mult"])
        if "bolus_mgkg" in d:
            a[:, 0, j] = a[:, 0, j] + float(d["bolus_mgkg"]) * BOLUS_STEP_FACTOR
    return a


@torch.no_grad()
def probe(model, state: dict, base_actions: torch.Tensor, arm: dict | None, seed: int, n_samples: int = 50,
          horizon: int = 90, baseline: torch.Tensor | None = None) -> torch.Tensor:
    """Response trajectory [B,H,3] of one arm relative to the baseline arm (same seed)."""
    if baseline is None:
        baseline = model.imagine(state, arm_actions(base_actions, None, horizon), n_samples, seed).mean(0)
    y = model.imagine(state, arm_actions(base_actions, arm, horizon), n_samples, seed).mean(0)
    return y - baseline


@torch.no_grad()
def run_probes(model, cases: D.CaseSet, probe_states: pd.DataFrame, arms_cfg: dict | None = None,
               arms: list | None = None, n_samples: int | None = None, seed: int = 0, chunk: int = 50,
               model_name: str | None = None, model_seed: int = 0, enc_steps: int = 120, device=None) -> pd.DataFrame:
    """Long table: model, seed, probe_id, caseid, subjectid, stratum, arm, step, d_bis, d_map, d_hr."""
    cfg = arms_cfg or load_arms()
    arm_names = arms or list(cfg["arms"])
    S = n_samples or cfg["n_samples"]
    H, hist = cfg["horizon_steps"], cfg["history_steps"]
    device = device or model.device
    name = model_name or getattr(model, "registry_info", {}).get("name", model.cfg["name"])
    model.eval()
    out = []
    for ci in range(0, len(probe_states), chunk):
        ps = probe_states.iloc[ci: ci + chunk]
        batch = D.window_batch(cases, ps, hist, 0, enc_steps, device=device)
        state = model.observe(batch["obs"], batch["mask"], batch["act"], batch["ctx"], batch["phase"])
        base = base_rates(batch["act"])
        s = seed + ci
        y0 = model.imagine(state, arm_actions(base, None, H), S, s).mean(0)
        for arm in arm_names:
            resp = probe(model, state, base, cfg["arms"][arm], s, S, H, baseline=y0).cpu().numpy()  # [B,H,3]
            B = resp.shape[0]
            out.append(pd.DataFrame({
                "probe_id": np.repeat(ps["probe_id"].to_numpy(), H), "caseid": np.repeat(ps["caseid"].to_numpy(), H),
                "subjectid": np.repeat(batch["subjectid"], H), "stratum": np.repeat(ps["stratum"].to_numpy(), H),
                "arm": arm, "step": np.tile(np.arange(1, H + 1), B),
                "d_bis": resp[..., 0].reshape(-1).astype(np.float32), "d_map": resp[..., 1].reshape(-1).astype(np.float32),
                "d_hr": resp[..., 2].reshape(-1).astype(np.float32)}))
    df = pd.concat(out, ignore_index=True)
    df.insert(0, "seed", model_seed)
    df.insert(0, "model", name)
    return df


def arm_coverage(cases: D.CaseSet, probe_states: pd.DataFrame, arms_cfg: dict | None = None) -> pd.DataFrame:
    """Share of probes whose arm rates stay within the training range (<= 99.5th percentile)."""
    cfg = arms_cfg or load_arms()
    batch = D.window_batch(cases, probe_states, cfg["history_steps"], 0)
    base = base_rates(batch["act"])
    scale = torch.as_tensor(cases.norm.act_scale)
    rows = []
    for arm, spec in cfg["arms"].items():
        a = arm_actions(base, spec, 1)[:, 0]
        within = (a <= scale).all(-1).float().mean().item()
        rows.append({"arm": arm, "frac_within_training_range": within,
                     "median_prop_mgkgh": float(a[:, 0].median()), "median_remi_ugkgmin": float(a[:, 1].median())})
    return pd.DataFrame(rows)


# ============================================================================ scoring

def _at(df: pd.DataFrame, step: int) -> pd.DataFrame:
    return df[df["step"] == step]


def probe_table(responses: pd.DataFrame, reference: pd.DataFrame, arms_cfg: dict | None = None):
    """Per-probe metrics for bootstrapping. Returns (sign_df, probe_df).

    sign_df: one row per model, seed, probe and sign arm with violation flags and 5-minute responses.
    probe_df: one row per model, seed and probe with Kendall tau, time-to-peak, interaction metrics.
    """
    cfg = arms_cfg or load_arms()
    tol, k = cfg["tolerance"], cfg["eval_step"]
    responses = responses.reset_index(drop=True)
    reference = reference.reset_index(drop=True)
    keys = ["probe_id", "arm"]
    ref5 = _at(reference, k)[keys + ["d_bis", "d_map"]].rename(columns={"d_bis": "ref_bis", "d_map": "ref_map"})
    r5 = _at(responses, k)
    sign = r5[r5["arm"].isin(cfg["sign_arms"])].merge(ref5, on=keys, how="left")
    for sig in ("bis", "map"):
        exp = sign["arm"].map(lambda a: cfg["arms"][a].get("expect", {}).get(sig))
        v = sign[f"d_{sig}"]
        sign[f"viol_{sig}"] = np.where(exp == "-", v > tol[sig], np.where(exp == "+", v < -tol[sig], False))
        sign[f"scored_{sig}"] = exp.notna()
        refv = sign[f"ref_{sig}"]
        ratio = v / refv.where(refv.abs() > tol[sig])
        sign[f"mag_{sig}"] = ratio
    sign["viol"] = sign["viol_bis"] | sign["viol_map"]
    sign["drug"] = sign["arm"].map(cfg["drug_of_arm"])

    # probe-level metrics
    lad = cfg["ladder"]
    wide = r5.pivot_table(index=["model", "seed", "probe_id", "caseid", "subjectid", "stratum"], columns="arm",
                          values="d_bis").reset_index()
    wide["baseline"] = 0.0
    taus = []
    for _, row in wide.iterrows():
        vals = [row.get(a, np.nan) for a in lad["arms"]]
        taus.append(kendalltau(lad["multipliers"], vals).statistic if np.all(np.isfinite(vals)) else np.nan)
    pdf = wide[["model", "seed", "probe_id", "caseid", "subjectid", "stratum"]].copy()
    pdf["tau"] = taus

    def ttp(df):
        b = df[df["arm"] == cfg["bolus_arm"]]
        if b.empty:
            return pd.Series(dtype=float)
        idx = b.groupby(["probe_id"])["d_bis"].idxmin()
        return b.loc[idx].set_index("probe_id")["step"] / 6.0

    t_ref = ttp(reference)
    t_mod = responses[responses["arm"] == cfg["bolus_arm"]]
    if not t_mod.empty:
        idx = t_mod.groupby(["model", "seed", "probe_id"])["d_bis"].idxmin()
        tm = t_mod.loc[idx, ["model", "seed", "probe_id", "step"]].assign(ttp_model=lambda d: d["step"] / 6.0)
        pdf = pdf.merge(tm.drop(columns="step"), on=["model", "seed", "probe_id"], how="left")
        pdf["ttp_ref"] = pdf["probe_id"].map(t_ref)
        pdf["ttp_err"] = pdf["ttp_model"] - pdf["ttp_ref"]

    hi, lo = cfg["interaction"]["high"], cfg["interaction"]["low"]
    if all(a in wide.columns for a in hi + lo):
        eff = (wide[hi[0]] - wide[hi[1]]) - (wide[lo[0]] - wide[lo[1]])
        pdf["interaction_effect"] = eff.to_numpy()
        pdf["interaction_deepens"] = (eff < 0).to_numpy()
        rw = _at(reference, k).pivot_table(index="probe_id", columns="arm", values="d_bis")
        ref_eff = (rw[hi[0]] - rw[hi[1]]) - (rw[lo[0]] - rw[lo[1]])
        pdf["interaction_effect_ref"] = pdf["probe_id"].map(ref_eff)
        pdf["interaction_agree_ref"] = np.sign(pdf["interaction_effect"]) == np.sign(pdf["interaction_effect_ref"])
    return sign, pdf


def summarize_sign(sign: pd.DataFrame, by=("model", "seed")) -> pd.DataFrame:
    flag_lo, flag_hi = 0.25, 4.0
    def agg(d):
        mag = pd.concat([d["mag_bis"], d["mag_map"]]).dropna()
        return pd.Series({
            "svr": d["viol"].mean(),
            "svr_propofol": d.loc[d["drug"] == "propofol", "viol"].mean(),
            "svr_remifentanil": d.loc[d["drug"] == "remifentanil", "viol"].mean(),
            "svr_bis": d.loc[d["scored_bis"], "viol_bis"].mean(),
            "svr_map": d.loc[d["scored_map"], "viol_map"].mean(),
            "mag_ratio_median": mag.median() if len(mag) else np.nan,
            "mag_ratio_q25": mag.quantile(.25) if len(mag) else np.nan,
            "mag_ratio_q75": mag.quantile(.75) if len(mag) else np.nan,
            "mag_frac_flagged": ((mag < flag_lo) | (mag > flag_hi)).mean() if len(mag) else np.nan,
            "n_probes": d["probe_id"].nunique(),
        })
    return sign.groupby(list(by)).apply(agg, include_groups=False).reset_index()


def score(responses: pd.DataFrame, reference: pd.DataFrame, arms_cfg: dict | None = None,
          by=("model", "seed")) -> pd.DataFrame:
    """Summary per model and seed: sign-violation rates, Kendall tau, time-to-peak error, magnitude
    ratio and interaction consistency."""
    sign, pdf = probe_table(responses, reference, arms_cfg)
    s = summarize_sign(sign, by)
    agg = {"tau_mean": ("tau", "mean")}
    if "ttp_err" in pdf:
        agg["ttp_err_median"] = ("ttp_err", "median")
    if "interaction_deepens" in pdf:
        agg["interaction_consistency"] = ("interaction_deepens", "mean")
        agg["interaction_agree_ref"] = ("interaction_agree_ref", "mean")
    p = pdf.groupby(list(by)).agg(**agg).reset_index()
    return s.merge(p, on=list(by), how="outer")


def svr_fn(drug: str | None = None, stratum: str | None = None):
    """Statistic for stats.patient_bootstrap on a sign table."""
    def fn(d):
        if drug:
            d = d[d["drug"] == drug]
        if stratum:
            d = d[d["stratum"] == stratum]
        return float(d["viol"].mean()) if len(d) else float("nan")
    return fn
