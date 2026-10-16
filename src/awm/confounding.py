"""E3 data analyses: event-triggered averages around remifentanil changes and incision, and the
naive dose-effect regression dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D

SPM = 6  # steps per minute


def remi_change_events(cases: D.CaseSet, threshold: float = 0.2, window_min: int = 1, refractory_min: int = 5,
                       pre_min: int = 5, post_min: int = 10, maintenance_only: bool = True) -> pd.DataFrame:
    """Steps where the mean remifentanil rate in the minute after differs from the minute before by
    at least ``threshold`` (relative). One event per ``refractory_min``; events need the full window."""
    w = window_min * SPM
    rows = []
    for c in cases:
        r = c.act[:, 1]
        before = pd.Series(r).rolling(w).mean().to_numpy()                 # mean over [t-w+1, t]
        after = pd.Series(r[::-1]).rolling(w).mean().to_numpy()[::-1]       # mean over [t, t+w-1]
        after = np.concatenate([after[1:], [np.nan]])                       # [t+1, t+w]
        rel = (after - before) / np.maximum(before, 1e-6)
        last = -10**9
        for t in range(pre_min * SPM, c.T - post_min * SPM):
            if maintenance_only and c.phase[t, 3] < 0.5:
                continue
            if not np.isfinite(rel[t]) or before[t] <= 0 or abs(rel[t]) < threshold or t - last < refractory_min * SPM:
                continue
            rows.append({"caseid": c.caseid, "subjectid": c.subjectid, "step": t,
                         "direction": "increase" if rel[t] > 0 else "decrease", "rel_change": rel[t]})
            last = t
    return pd.DataFrame(rows)


def incision_events(cases: D.CaseSet, pre_min: int = 5, post_min: int = 10) -> pd.DataFrame:
    rows = [{"caseid": c.caseid, "subjectid": c.subjectid, "step": c.opstart_step, "direction": "incision",
             "rel_change": np.nan} for c in cases
            if c.opstart_step - pre_min * SPM >= 0 and c.opstart_step + post_min * SPM < c.T]
    return pd.DataFrame(rows)


def event_triggered(cases: D.CaseSet, events: pd.DataFrame, pre_min: int = 5, post_min: int = 10) -> pd.DataFrame:
    """Long table of signals aligned on events: event, direction, subjectid, t_min, signal, value
    (observations only where observed; doses always)."""
    rel = np.arange(-pre_min * SPM, post_min * SPM + 1)
    out = []
    for i, ev in enumerate(events.itertuples()):
        c = cases[ev.caseid]
        idx = ev.step + rel
        vals = {"bis": np.where(c.mask[idx, 0] > 0, c.obs[idx, 0], np.nan),
                "map": np.where(c.mask[idx, 1] > 0, c.obs[idx, 1], np.nan),
                "hr": np.where(c.mask[idx, 2] > 0, c.obs[idx, 2], np.nan),
                "prop_mgkgh": c.act[idx, 0], "remi_ugkgmin": c.act[idx, 1]}
        for sig, v in vals.items():
            out.append(pd.DataFrame({"event": i, "caseid": ev.caseid, "subjectid": ev.subjectid,
                                     "direction": ev.direction, "t_min": rel / SPM, "signal": sig, "value": v}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def pre_change_slope(eta: pd.DataFrame, signal: str = "map", pre_min: float = 5.0) -> pd.DataFrame:
    """Per event: OLS slope (units/min) of ``signal`` over [-pre_min, 0)."""
    d = eta[(eta["signal"] == signal) & (eta["t_min"] < 0) & (eta["t_min"] >= -pre_min)].dropna(subset=["value"])
    def slope(g):
        return np.polyfit(g["t_min"], g["value"], 1)[0] if g["t_min"].nunique() > 2 else np.nan
    s = d.groupby(["event", "caseid", "subjectid", "direction"])[["t_min", "value"]].apply(slope)
    return s.rename("slope").reset_index()


def eta_bootstrap(eta: pd.DataFrame, n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Event-triggered means with patient-bootstrap 95% bands (vectorized over time points).

    Returns direction, signal, t_min, estimate, lo, hi."""
    rng = np.random.default_rng(seed)
    rows = []
    for (dname, sig), g in eta.groupby(["direction", "signal"]):
        V = g.pivot_table(index=["event", "subjectid"], columns="t_min", values="value", dropna=False)
        subj = V.index.get_level_values("subjectid").to_numpy()
        X = V.to_numpy(dtype=float)
        ok = np.isfinite(X)
        Xz = np.where(ok, X, 0.0)
        uniq, inv = np.unique(subj, return_inverse=True)
        counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n)  # [n, subjects]
        W = counts[:, inv].astype(float)                                                   # [n, events]
        means = (W @ Xz) / np.maximum(W @ ok, 1e-12)
        est = np.nanmean(X, axis=0)
        lo, hi = np.nanquantile(np.where(W @ ok > 0, means, np.nan), [0.025, 0.975], axis=0)
        rows.append(pd.DataFrame({"direction": dname, "signal": sig, "t_min": V.columns.to_numpy(),
                                  "estimate": est, "lo": lo, "hi": hi, "n_events": len(X)}))
    return pd.concat(rows, ignore_index=True)


def regression_frame(cases: D.CaseSet, cohort: pd.DataFrame, horizon_min: int = 5, stride: int = 6) -> pd.DataFrame:
    """Rows every ``stride`` steps in maintenance: 5-min change in BIS/MAP, change in each drug rate
    (mean of the next 5 min minus mean of the previous 5 min), current BIS/MAP and covariates."""
    h = horizon_min * SPM
    cov = cohort.set_index("caseid")
    rows = []
    for c in cases:
        for t in range(h, c.T - h, stride):
            if c.phase[t, 3] < 0.5 or c.mask[t, 0] == 0 or c.mask[t, 1] == 0:
                continue
            if c.mask[t + h, 0] == 0 or c.mask[t + h, 1] == 0:
                continue
            r = cov.loc[c.caseid]
            rows.append({
                "caseid": c.caseid, "subjectid": c.subjectid, "step": t,
                "d_bis": c.obs[t + h, 0] - c.obs[t, 0], "d_map": c.obs[t + h, 1] - c.obs[t, 1],
                "d_prop": c.act[t + 1: t + 1 + h, 0].mean() - c.act[t - h + 1: t + 1, 0].mean(),
                "d_remi": c.act[t + 1: t + 1 + h, 1].mean() - c.act[t - h + 1: t + 1, 1].mean(),
                "bis": c.obs[t, 0], "map": c.obs[t, 1], "post_incision": c.phase[t, 1],
                "age": r["age"], "male": float(str(r["sex"]).upper().startswith("M")), "weight": r["weight"],
                "height": r["height"], "asa": r["asa"]})
    return pd.DataFrame(rows)
