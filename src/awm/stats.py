"""Statistics: patient bootstrap (resample patients, not rows), Spearman, clustered OLS."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats as sps


def patient_bootstrap(df: pd.DataFrame, fn: Callable[[pd.DataFrame], float], n: int = 1000, seed: int = 0,
                      cluster: str = "subjectid", alpha: float = 0.05) -> dict:
    """Point estimate and percentile CI of ``fn(df)`` resampling ``cluster`` units with replacement."""
    est = fn(df)
    groups = {k: idx for k, idx in df.groupby(cluster).indices.items()}
    keys = np.array(list(groups))
    if len(keys) < 2:
        return {"estimate": est, "lo": np.nan, "hi": np.nan, "n_clusters": len(keys)}
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    for b in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([groups[k] for k in pick])
        vals[b] = fn(df.iloc[idx])
    vals = vals[np.isfinite(vals)]
    lo, hi = (np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if len(vals) else (np.nan, np.nan))
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "n_clusters": len(keys)}


def bootstrap_by(df: pd.DataFrame, by: list, fn: Callable, n: int = 1000, seed: int = 0,
                 cluster: str = "subjectid") -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **patient_bootstrap(g, fn, n, seed, cluster)})
    return pd.DataFrame(rows)


def paired_difference(df_a: pd.DataFrame, df_b: pd.DataFrame, fn: Callable, n: int = 1000, seed: int = 0,
                      cluster: str = "subjectid") -> dict:
    """Bootstrap CI of fn(a) - fn(b), resampling the same patients for both (paired)."""
    est = fn(df_a) - fn(df_b)
    ga, gb = df_a.groupby(cluster).indices, df_b.groupby(cluster).indices
    keys = np.array(sorted(set(ga) | set(gb)))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        ia = np.concatenate([ga[k] for k in pick if k in ga] or [np.array([], dtype=int)])
        ib = np.concatenate([gb[k] for k in pick if k in gb] or [np.array([], dtype=int)])
        if len(ia) and len(ib):
            vals.append(fn(df_a.iloc[ia]) - fn(df_b.iloc[ib]))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    lo, hi = np.quantile(vals, [0.025, 0.975]) if len(vals) else (np.nan, np.nan)
    return {"estimate": est, "lo": float(lo), "hi": float(hi)}


def spearman(x, y, n_boot: int = 0, seed: int = 0) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return {"rho": np.nan, "p": np.nan, "n": int(len(x)), "lo": np.nan, "hi": np.nan}
    r = sps.spearmanr(x, y)
    out = {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(x)), "lo": np.nan, "hi": np.nan}
    if n_boot:
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(x), len(x))
            v = sps.spearmanr(x[i], y[i]).statistic
            if np.isfinite(v):
                bs.append(v)
        if bs:
            out["lo"], out["hi"] = map(float, np.quantile(bs, [0.025, 0.975]))
    return out


def cluster_ols(df: pd.DataFrame, formula: str, cluster: str = "subjectid"):
    """OLS with patient-clustered standard errors. Returns (fitted result, tidy coefficient table)."""
    import statsmodels.formula.api as smf

    model = smf.ols(formula, data=df, missing="drop")
    groups = pd.factorize(df.loc[model.data.row_labels, cluster])[0]
    res = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    ci = res.conf_int()
    tidy = pd.DataFrame({"term": res.params.index, "coef": res.params.values, "se": res.bse.values,
                         "lo": ci[0].values, "hi": ci[1].values, "p": res.pvalues.values})
    return res, tidy
