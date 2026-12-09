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


def magnitude_median(d: pd.DataFrame) -> float:
    """Median magnitude ratio (model / truth) over the BIS and MAP responses of the sign arms."""
    v = pd.concat([d["mag_bis"], d["mag_map"]]).dropna()
    return float(v.median()) if len(v) else float("nan")


def check_e6(sign_by_arm: dict, crit: dict | None = None, n_boot: int = 1000) -> pd.DataFrame:
    """E6 (redesigned): is attenuation caused by hidden confounding?

    ``sign_by_arm``: arm -> sign table scored against the PAS truth (probes.probe_table). Per model
    family (seeds pooled): median magnitude ratio in each arm, paired patient-bootstrap differences
    b - a2 (hidden confounding) and b - a1 (feedback on observed signals), and the outcome class.
    """
    crit = crit or load_criteria()
    c = crit["E6"]
    lo_cut, min_diff = c["attenuated_below"], c["min_diff"]
    rows = []
    fams = sorted({family_of(m) for t in sign_by_arm.values() for m in t["model"].unique()})
    for fam in fams:
        sub = {arm: t[t["model"].map(family_of) == fam] for arm, t in sign_by_arm.items()}
        if any(s.empty for s in sub.values()):
            continue
        r = {arm: magnitude_median(s) for arm, s in sub.items()}
        conf = stats.paired_difference(sub["b"], sub["a2"], magnitude_median, n=n_boot)
        feed = stats.paired_difference(sub["b"], sub["a1"], magnitude_median, n=n_boot)
        sig = conf["estimate"] >= min_diff and conf["lo"] > 0
        att_a2, att_b = r["a2"] < lo_cut, r["b"] < lo_cut
        if att_a2 and not att_b and sig:
            outcome = "hidden confounding causes the attenuation"
        elif att_a2 and att_b:
            outcome = "attenuated without confounding" + (" (confounding adds to it)" if sig else "")
        elif not att_a2 and not att_b:
            outcome = "accurate in both"
        else:
            outcome = "mixed / unexpected"
        rows.append({"family": fam, **{f"ratio_{a}": v for a, v in r.items()},
                     "diff_b_minus_a2": conf["estimate"], "diff_b_minus_a2_lo": conf["lo"],
                     "diff_b_minus_a2_hi": conf["hi"], "diff_b_minus_a1": feed["estimate"],
                     "diff_b_minus_a1_lo": feed["lo"], "diff_b_minus_a1_hi": feed["hi"], "outcome": outcome})
    out = pd.DataFrame(rows)
    bb = out[out["family"].isin(crit["black_box_families"])]
    if bb.empty:
        report("E6 (confounding causes attenuation)", None, "needs black-box results in all three arms")
        return out
    n_yes = int((bb["outcome"] == "hidden confounding causes the attenuation").sum())
    report("E6 (confounding causes attenuation)", bool(n_yes > len(bb) / 2),
           f"{n_yes}/{len(bb)} black-box families attenuated (median ratio < {lo_cut}) in a2 but not in b, "
           f"with b - a2 >= {min_diff} and CI > 0")
    return out


E5_FOOLED, E5_PROTECTED, E5_BOTH = "fooled by confounding", "protected", "attenuated without confounding"


def check_e5(sign_a2: pd.DataFrame, sign_b: pd.DataFrame, crit: dict | None = None, n_boot: int = 1000) -> pd.DataFrame:
    """E5 (redesigned): does dose blocking explain the hybrid's protection from confounding?

    ``sign_a2`` / ``sign_b``: sign tables scored against the PAS truth (probes.probe_table) for the
    confounded and control arms. Variants are identified by model name (seeds pooled); every variant
    listed in the criteria must be present in both tables.
    """
    crit = crit or load_criteria()
    c = crit["E5"]
    lo_cut, min_diff, rev = c["attenuated_below"], c["min_diff"], c["reversed_below"]
    name = lambda m: m.replace("_quick", "")
    remi = lambda d: magnitude_median(d[d["drug"] == "remifentanil"])
    rows = []
    for v in c["variants"]:
        a2, b = sign_a2[sign_a2["model"].map(name) == v], sign_b[sign_b["model"].map(name) == v]
        if a2.empty or b.empty:
            rows.append({"variant": v, "outcome": "missing"})
            continue
        r_a2, r_b = magnitude_median(a2), magnitude_median(b)
        d = stats.paired_difference(b, a2, magnitude_median, n=n_boot)
        rm = stats.patient_bootstrap(a2, remi, n=n_boot)
        att_a2, att_b = r_a2 < lo_cut, r_b < lo_cut
        sig = d["estimate"] >= min_diff and d["lo"] > 0
        if att_a2 and not att_b and sig:
            outcome = E5_FOOLED
        elif att_a2 and att_b:
            outcome = E5_BOTH
        elif not att_a2 and not att_b:
            outcome = E5_PROTECTED
        else:
            outcome = "mixed / unexpected"
        rows.append({"variant": v, "ratio_a2": r_a2, "ratio_b": r_b, "diff_b_minus_a2": d["estimate"],
                     "diff_lo": d["lo"], "diff_hi": d["hi"], "remi_ratio_a2": rm["estimate"], "remi_lo": rm["lo"],
                     "remi_hi": rm["hi"], "remi_ratio_b": remi(b),
                     "remi_backwards_a2": bool(rm["estimate"] < rev and rm["hi"] < rev), "outcome": outcome})
    out = pd.DataFrame(rows)
    cls = dict(zip(out["variant"], out["outcome"]))
    rsd, nopk = cls.get("hybrid_residual_sees_dose"), cls.get("hybrid_no_pk")
    if "missing" in cls.values():
        verdict, why = None, "needs both variants in both arms"
    elif E5_BOTH in cls.values():
        verdict, why = None, "a variant is attenuated in the control arm too, so it says nothing about confounding"
    elif rsd == E5_FOOLED and nopk == E5_FOOLED:
        verdict, why = True, "both variants are fooled once doses reach the network: dose blocking explains the protection"
    elif rsd == E5_PROTECTED and nopk == E5_FOOLED:
        verdict, why = False, "the PK/PD prior protects even when doses are visible: blocking is not necessary"
    elif rsd == E5_PROTECTED and nopk == E5_PROTECTED:
        verdict, why = False, "both variants are protected: the protection comes from elsewhere"
    else:
        verdict, why = False, "mixed / unexpected pattern"
    detail = "; ".join(f"{r.variant}: {r.outcome}" + (f" (a2 {r.ratio_a2:.3f}, b {r.ratio_b:.3f}, b - a2 "
                       f"{r.diff_b_minus_a2:.3f} [{r.diff_lo:.3f}, {r.diff_hi:.3f}])" if r.outcome != "missing" else "")
                       for r in out.itertuples())
    report("E5 (dose blocking explains protection)", verdict, f"{why} | {detail}")
    return out


def e6p2_family_contrast(true_df: pd.DataFrame, meta: pd.DataFrame, family: str, col: str = "return",
                         n_boot: int = 1000) -> dict:
    """b-trained minus a2-trained true return for one family: per start, mean over policy seeds; then the
    mean over starts with a patient-bootstrap CI. ``meta``: policy, family, arm (a2/b), policy_seed."""
    d = true_df.merge(meta, on="policy")
    d = d[d["family"] == family]
    per = d.groupby(["start", "subjectid", "arm"])[col].mean().unstack("arm").dropna().reset_index()
    if per.empty or not {"a2", "b"} <= set(per.columns):
        return {"estimate": np.nan, "lo": np.nan, "hi": np.nan, "r_a2": np.nan, "r_b": np.nan}
    per["diff"] = per["b"] - per["a2"]
    bs = stats.patient_bootstrap(per, lambda x: float(x["diff"].mean()), n=n_boot)
    return {**bs, "r_a2": float(per["a2"].mean()), "r_b": float(per["b"].mean())}


def check_e6_phase2(true_df: pd.DataFrame, meta: pd.DataFrame, crit: dict | None = None,
                    n_boot: int = 1000) -> pd.DataFrame:
    """E6 phase 2: does training in the confounded (a2) world model give worse dosing of the true patient?"""
    crit = crit or load_criteria()
    c = crit["E6_phase2"]
    rows = []
    for fam in c["families"]:
        r = e6p2_family_contrast(true_df, meta, fam, n_boot=n_boot)
        hurt = bool(np.isfinite(r["estimate"]) and r["estimate"] >= 0 and r["lo"] > 0
                    and r["estimate"] >= c["min_rel_diff"] * abs(r["r_b"]))
        rows.append({"family": fam, "black_box": fam in c["black_box"], "true_return_a2": r["r_a2"],
                     "true_return_b": r["r_b"], "diff_b_minus_a2": r["estimate"], "diff_lo": r["lo"],
                     "diff_hi": r["hi"], "confounding_hurts": hurt})
    df = pd.DataFrame(rows)
    bb = df[df["black_box"]]
    n_hurt = int(bb["confounding_hurts"].sum())
    detail = "; ".join(f"{r.family}: b - a2 {r.diff_b_minus_a2:.3f} [{r.diff_lo:.3f}, {r.diff_hi:.3f}] "
                       f"(a2 {r.true_return_a2:.3f}, b {r.true_return_b:.3f})" for r in df.itertuples())
    report("E6 phase 2 (confounded world models give worse true dosing)", n_hurt >= c["min_families"],
           f"{n_hurt}/{len(bb)} black-box families worse in truth when trained on a2 | {detail}")
    return df
