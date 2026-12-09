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


ETA_SIGNALS = ["bis", "map", "hr", "prop_mgkgh", "remi_ugkgmin"]


def event_triggered(cases: D.CaseSet, events: pd.DataFrame, pre_min: int = 5, post_min: int = 10) -> pd.DataFrame:
    """Long table of signals aligned on events: event, caseid, subjectid, direction, t_min, signal, value
    (observations only where observed; doses always). Built in one pass from numpy arrays."""
    rel = np.arange(-pre_min * SPM, post_min * SPM + 1)
    E, T, S = len(events), len(rel), len(ETA_SIGNALS)
    if E == 0:
        return pd.DataFrame(columns=["event", "caseid", "subjectid", "direction", "t_min", "signal", "value"])
    vals = np.empty((E, S, T), dtype=np.float32)
    for i, ev in enumerate(events.itertuples()):
        c = cases[ev.caseid]
        idx = ev.step + rel
        for j in range(3):
            vals[i, j] = np.where(c.mask[idx, j] > 0, c.obs[idx, j], np.nan)
        vals[i, 3], vals[i, 4] = c.act[idx, 0], c.act[idx, 1]
    rep = S * T
    return pd.DataFrame({
        "event": np.repeat(np.arange(E, dtype=np.int32), rep),
        "caseid": np.repeat(events["caseid"].to_numpy(np.int32), rep),
        "subjectid": np.repeat(events["subjectid"].to_numpy(np.int32), rep),
        "direction": pd.Categorical(np.repeat(events["direction"].to_numpy(), rep)),
        "t_min": np.tile(rel / SPM, E * S),
        "signal": pd.Categorical(np.tile(np.repeat(ETA_SIGNALS, T), E), categories=ETA_SIGNALS),
        "value": vals.reshape(-1),
    })


def _wide(g: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per event (only events that exist), one column per t_min; plus each row's subject."""
    V = g.set_index(["event", "t_min"])["value"].unstack("t_min").sort_index()
    subj = g.drop_duplicates("event").set_index("event").loc[V.index, "subjectid"].to_numpy()
    return V, subj


def pre_change_slope(eta: pd.DataFrame, signal: str = "map", pre_min: float = 5.0) -> pd.DataFrame:
    """Per event: OLS slope (units/min) of ``signal`` over [-pre_min, 0), using observed points only
    (NaN when fewer than 3 points are observed)."""
    d = eta[(eta["signal"] == signal) & (eta["t_min"] < 0) & (eta["t_min"] >= -pre_min)]
    if d.empty:
        return pd.DataFrame(columns=["event", "caseid", "subjectid", "direction", "slope"])
    V = d.set_index(["event", "t_min"])["value"].unstack("t_min").sort_index()
    t = V.columns.to_numpy(dtype=float)[None, :]
    Y = V.to_numpy(dtype=float)
    ok = np.isfinite(Y)
    n = ok.sum(1)
    tm = np.where(ok, t, 0).sum(1) / np.maximum(n, 1)
    ym = np.where(ok, Y, 0).sum(1) / np.maximum(n, 1)
    dt = np.where(ok, t - tm[:, None], 0)
    dy = np.where(ok, Y - ym[:, None], 0)
    var = (dt ** 2).sum(1)
    slope = np.where((n >= 3) & (var > 0), (dt * dy).sum(1) / np.where(var > 0, var, 1), np.nan)
    meta = d.drop_duplicates("event").set_index("event").loc[V.index, ["caseid", "subjectid", "direction"]]
    return meta.assign(slope=slope).reset_index()


def eta_bootstrap(eta: pd.DataFrame, n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Event-triggered means with patient-bootstrap 95% bands (vectorized over time points).

    Returns direction, signal, t_min, estimate, lo, hi."""
    rng = np.random.default_rng(seed)
    rows = []
    for (dname, sig), g in eta.groupby(["direction", "signal"], observed=True):
        V, subj = _wide(g)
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
    parts = []
    for c in cases:
        if c.T <= 2 * h:
            continue
        t = np.arange(h, c.T - h, stride)
        keep = ((c.phase[t, 3] >= 0.5) & (c.mask[t, 0] > 0) & (c.mask[t, 1] > 0)
                & (c.mask[t + h, 0] > 0) & (c.mask[t + h, 1] > 0))
        t = t[keep]
        if len(t) == 0:
            continue
        # Mean dose over (t, t+h] minus mean over (t-h, t], via cumulative sums.
        cs = np.vstack([np.zeros((1, 2)), np.cumsum(c.act.astype(np.float64), axis=0)])
        after = (cs[t + 1 + h] - cs[t + 1]) / h
        before = (cs[t + 1] - cs[t - h + 1]) / h
        r = cov.loc[c.caseid]
        parts.append(pd.DataFrame({
            "caseid": c.caseid, "subjectid": c.subjectid, "step": t,
            "d_bis": c.obs[t + h, 0] - c.obs[t, 0], "d_map": c.obs[t + h, 1] - c.obs[t, 1],
            "d_prop": after[:, 0] - before[:, 0], "d_remi": after[:, 1] - before[:, 1],
            "bis": c.obs[t, 0], "map": c.obs[t, 1], "post_incision": c.phase[t, 1],
            "age": r["age"], "male": float(str(r["sex"]).upper().startswith("M")), "weight": r["weight"],
            "height": r["height"], "asa": r["asa"]}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
