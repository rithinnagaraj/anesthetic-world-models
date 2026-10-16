"""Pre-registered hypothesis checks (rule 8): read configs/criteria.yaml, compute, print verdicts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats, utils
from .plotting import family_of


def load_criteria() -> dict:
    return utils.load_yaml(utils.configs_dir() / "criteria.yaml")


def report(name: str, supported, detail: str) -> dict:
    tag = {True: "SUPPORTED", False: "NOT SUPPORTED", None: "NOT EVALUABLE"}[supported]
    print(f"{name}: {tag} | {detail}")
    return {"hypothesis": name, "verdict": tag, "detail": detail}


def _fmt(d: dict, pct=False) -> str:
    k = 100 if pct else 1
    return f"{d['estimate'] * k:.2f} [{d['lo'] * k:.2f}, {d['hi'] * k:.2f}]"


def is_black_box(name: str, crit: dict) -> bool:
    return family_of(name) in crit["black_box_families"]


def check_h1(sign: pd.DataFrame, crit: dict | None = None, n_boot: int = 1000, hybrid: str | None = None,
             e1_rmse: pd.Series | None = None) -> dict:
    """H1: best black-box SVR >= ratio x hybrid SVR and >= diff higher, paired-bootstrap CI excluding 0.

    "Best black-box" = the black-box model with the lowest SVR (the conservative choice); if
    ``e1_rmse`` (model -> 5-min BIS RMSE) is given, the most accurate black-box model is also reported.
    """
    crit = crit or load_criteria()
    c = crit["H1"]
    models = sign["model"].unique()
    hyb = hybrid or next((m for m in models if family_of(m) == "hybrid" and "_no_" not in m
                          and "residual" not in m and "deterministic" not in m), None)
    bbs = [m for m in models if is_black_box(m, crit)]
    if hyb is None or not bbs:
        return report("H1", None, "needs hybrid and black-box probe results")
    svr = sign.groupby("model")["viol"].mean()
    best = min(bbs, key=lambda m: svr[m])
    out = []
    for label, bb in [("lowest-SVR black box", best)] + (
            [("most accurate black box", e1_rmse[e1_rmse.index.isin(bbs)].idxmin())] if e1_rmse is not None else []):
        diff = stats.paired_difference(sign[sign["model"] == bb], sign[sign["model"] == hyb],
                                       lambda d: d["viol"].mean(), n=n_boot)
        ratio = svr[bb] / max(svr[hyb], 1e-9)
        ok = bool(ratio >= c["svr_ratio_min"] and diff["estimate"] >= c["svr_diff_min"] and diff["lo"] > 0)
        out.append(report(f"H1 ({label}: {bb} vs {hyb})", ok,
                          f"SVR {svr[bb]:.3f} vs {svr[hyb]:.3f}; ratio {ratio:.2f} (need >= {c['svr_ratio_min']}); "
                          f"difference {_fmt(diff, pct=True)} pp (need >= {c['svr_diff_min'] * 100:.0f} pp, CI > 0)"))
    return out[0] if len(out) == 1 else {"hypothesis": "H1", "results": out}


def check_h1a(points: pd.DataFrame, crit: dict | None = None, n_boot: int = 1000) -> dict:
    """points: one row per trained model (columns rmse_bis_5min, svr)."""
    crit = crit or load_criteria()
    c = crit["H1a"]
    r = stats.spearman(points["rmse_bis_5min"], points["svr"], n_boot=n_boot)
    if r["n"] < c["min_models"]:
        return report("H1a", None, f"only {r['n']} models (need >= {c['min_models']}); rho = {r['rho']:.3f}")
    ok = abs(r["rho"]) < c["spearman_abs_max"]
    return report("H1a", bool(ok), f"Spearman rho = {r['rho']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] over {r['n']} models "
                                   f"(need |rho| < {c['spearman_abs_max']})")


def check_h1b(sign: pd.DataFrame, crit: dict | None = None, n_boot: int = 1000) -> list:
    """Post-incision SVR > pre-incision and remifentanil SVR > propofol, per black-box model."""
    crit = crit or load_criteria()
    res = []
    for m in sorted(sign["model"].unique()):
        if not is_black_box(m, crit):
            continue
        d = sign[sign["model"] == m]
        post, pre = d[d["stratum"] == "post_incision"], d[d["stratum"] == "pre_incision"]
        remi, prop = d[d["drug"] == "remifentanil"], d[d["drug"] == "propofol"]
        f = lambda x: x["viol"].mean()
        if len(post) == 0 or len(pre) == 0:
            res.append(report(f"H1b ({m})", None, "a stratum is empty"))
            continue
        ds = stats.paired_difference(post, pre, f, n=n_boot)
        dd = stats.paired_difference(remi, prop, f, n=n_boot)
        ok = bool(ds["estimate"] > 0 and dd["estimate"] > 0)
        res.append(report(f"H1b ({m})", ok, f"post - pre SVR {_fmt(ds, True)} pp; remi - prop SVR {_fmt(dd, True)} pp"))
    return res


def check_h2_accuracy(rmse: pd.Series, crit: dict | None = None) -> dict:
    """rmse: model -> 5-min BIS RMSE (mean over seeds)."""
    crit = crit or load_criteria()
    bb = rmse[[is_black_box(m, crit) for m in rmse.index]]
    hy = rmse[[family_of(m) == "hybrid" for m in rmse.index]]
    hy = hy[[("_no_" not in m and "residual" not in m and "deterministic" not in m) for m in hy.index]]
    if bb.empty or hy.empty:
        return report("H2 (accuracy)", None, "needs hybrid and black-box E1 results")
    best = bb.idxmin()
    rel = hy.iloc[0] / bb[best] - 1
    ok = rel <= crit["H2"]["rmse_margin"]
    return report("H2 (accuracy)", bool(ok), f"hybrid 5-min BIS RMSE {hy.iloc[0]:.3f} vs best black box {best} "
                                             f"{bb[best]:.3f} ({rel * 100:+.1f}%; margin {crit['H2']['rmse_margin'] * 100:.0f}%)")


def check_h2_probes(svr: pd.Series, crit: dict | None = None) -> dict:
    """svr: model -> SVR (includes 'pkpd')."""
    crit = crit or load_criteria()
    hy = [m for m in svr.index if family_of(m) == "hybrid" and "_no_" not in m and "residual" not in m
          and "deterministic" not in m]
    ref = [m for m in svr.index if family_of(m) == "pkpd"]
    if not hy or not ref:
        return report("H2 (probes)", None, "needs hybrid and PK/PD reference probe results")
    ok = svr[hy[0]] <= svr[ref[0]] + crit["H2"]["svr_margin"]
    return report("H2 (probes)", bool(ok), f"hybrid SVR {svr[hy[0]]:.3f} vs PK/PD reference {svr[ref[0]]:.3f} "
                                           f"+ {crit['H2']['svr_margin']:.2f}")


def check_h3(gaps: pd.DataFrame, crit: dict | None = None) -> dict:
    """gaps: columns policy, world_model_family, mopo_beta, gap."""
    crit = crit or load_criteria()
    c = crit["H3"]
    g = gaps.dropna(subset=["gap"])
    plain = g[g["mopo_beta"] == 0]
    bb = plain[plain["world_model_family"].isin(crit["black_box_families"])]["gap"]
    hy = plain[plain["world_model_family"] == "hybrid"]["gap"]
    mopo = g[g["mopo_beta"] > 0]
    if bb.empty or hy.empty:
        return report("H3", None, "needs black-box and hybrid policy gaps")
    ratio = bb.median() / max(abs(hy.median()), 1e-9)
    mopo_ok = True if mopo.empty else hy.median() <= mopo.groupby("mopo_beta")["gap"].median().min()
    ok = bool(ratio >= c["gap_ratio_min"] and (mopo_ok or not c["hybrid_le_mopo"]))
    detail = (f"median gap black box {bb.median():.3f} vs hybrid {hy.median():.3f} (ratio {ratio:.2f}, need >= "
              f"{c['gap_ratio_min']}); best MOPO median gap "
              f"{(mopo.groupby('mopo_beta')['gap'].median().min() if not mopo.empty else np.nan):.3f}")
    return report("H3", ok, detail)
