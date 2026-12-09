#!/usr/bin/env python
"""E5 follow-up: split each hybrid probe response into its pharmacology (PK/PD) part and its residual part.

    python scripts/e5_decompose.py [--final] [--arms a2 b] [--device cuda]

For the hybrid and the two E5 variants (3 seeds each) trained on the E6 arms, every probe is imagined
exactly as in probes.run_probes (same probes, same seeds, same 50 samples, common random numbers), but
the mean prediction is recorded in two parts:

    prediction = PD(Ce; z)  [pharmacology block]  +  g(h, s)  [residual network]

Response = arm - baseline for each part, 5 min after the dose change (``eval_step``), divided by the
PAS truth. In the original hybrid the residual never sees doses, so its part must be ~0. If the
"residual sees dose" variant cancels the pharmacology for remifentanil in a2, its residual part is
about minus its pharmacology part there. Writes artifacts/results/E5_decomposition[_final]/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import data as D  # noqa: E402
from awm import pas_env, probes, registry, stats, utils  # noqa: E402

ARMS = {"a2": "semisynth_a2", "b": "semisynth_b"}
MODELS = ["hybrid_residual_sees_dose", "hybrid_no_pk", "hybrid"]


@torch.no_grad()
def parts_at(model, state, future_act, n_samples, seed, k):
    """Mean pharmacology and residual parts (physical units, [B,3]) after ``k`` steps of ``future_act``."""
    g = utils.make_generator(seed, future_act.device)
    r = model.rollout_init(state, n_samples, g)
    phase = D.extrapolate_phase(state["last_phase"], future_act.shape[1]) if "last_phase" in state else None
    B = future_act.shape[0]
    for h in range(k):
        a = future_act[:, h].repeat(n_samples, 1)
        ph = phase[:, h].repeat(n_samples, 1) if phase is not None else None
        _, r = model.rollout_step(r, a, g, ph)
    mu = r["mu"]                                              # obs_inv(pd_n + g_mu), physical
    res = r["residual"] * model.norm.t("obs_sd", r["residual"])  # g_mu in physical units
    pd_ = mu - res
    return pd_.view(n_samples, B, 3).mean(0), res.view(n_samples, B, 3).mean(0)


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="test split (else validation)")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    dev = utils.get_device(args.device)
    split = "test" if args.final else "val"
    out = utils.results_dir("E5_decomposition" + ("_final" if args.final else ""))
    cfg = probes.load_arms()
    H, hist, k, tol = cfg["horizon_steps"], cfg["history_steps"], cfg["eval_step"], cfg["tolerance"]
    sign_arms = cfg["sign_arms"]
    t0 = time.time()
    rows = []
    for arm in args.arms:
        dv = ARMS[arm]
        cases = D.load_split(split, final=args.final, data_version=dv)
        ps = D.load_probe_states(split, final=args.final, data_version=dv)
        ps = ps[ps["caseid"].isin(cases.by_id)].reset_index(drop=True)
        truth = pas_env.true_probe_responses(cases, ps, cfg, arms=sign_arms)
        ref = truth[truth["step"] == k].set_index(["probe_id", "arm"])[["d_bis", "d_map"]]
        models = registry.load_world_models(args.models, args.seeds, data_version=dv, device=dev)
        for (name, seed), m in models.items():
            m.eval()
            for ci in range(0, len(ps), 50):  # same chunks and seeds as probes.run_probes
                p = ps.iloc[ci: ci + 50]
                batch = D.window_batch(cases, p, hist, 0, 120, device=dev)
                state = m.observe(batch["obs"], batch["mask"], batch["act"], batch["ctx"], batch["phase"])
                base = probes.base_rates(batch["act"])
                s = 0 + ci
                pd0, rs0 = parts_at(m, state, probes.arm_actions(base, None, H), args.n_samples, s, k)
                for a in sign_arms:
                    pd1, rs1 = parts_at(m, state, probes.arm_actions(base, cfg["arms"][a], H), args.n_samples, s, k)
                    dpd, drs = (pd1 - pd0).cpu().numpy(), (rs1 - rs0).cpu().numpy()
                    for j, pid in enumerate(p["probe_id"].to_numpy()):
                        rb, rm = ref.loc[(pid, a)]
                        for sig, col, rv in (("bis", 0, rb), ("map", 1, rm)):
                            rows.append({"arm_data": arm, "model": name, "seed": seed, "probe_id": int(pid),
                                         "caseid": int(p["caseid"].iloc[j]), "subjectid": int(batch["subjectid"][j]),
                                         "probe_arm": a, "drug": cfg["drug_of_arm"][a], "signal": sig,
                                         "d_pd": float(dpd[j, col]), "d_res": float(drs[j, col]),
                                         "ref": float(rv), "scored": abs(float(rv)) > tol[sig]})
            print(f"[{arm}] {name} seed {seed} done ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rows)
    df["d_total"] = df["d_pd"] + df["d_res"]
    df.to_parquet(out / "decomposition.parquet", index=False)

    sc = df[df["scored"]].copy()
    for part in ("total", "pd", "res"):
        sc[f"ratio_{part}"] = sc[f"d_{part}"] / sc["ref"]
    summ = []
    for (arm, model, drug), g in sc.groupby(["arm_data", "model", "drug"]):
        row = {"arm": arm, "model": model, "drug": drug, "n": len(g)}
        for part in ("total", "pd", "res"):
            row[f"ratio_{part}"] = float(g[f"ratio_{part}"].median())
            bs = stats.patient_bootstrap(g, lambda d, c=f"ratio_{part}": float(d[c].median()), n=1000, seed=0)
            row[f"ratio_{part}_lo"], row[f"ratio_{part}_hi"] = bs["lo"], bs["hi"]
        summ.append(row)
    for (arm, model, drug, seed), g in sc.groupby(["arm_data", "model", "drug", "seed"]):
        summ.append({"arm": arm, "model": model, "drug": drug, "seed": seed, "n": len(g),
                     **{f"ratio_{p}": float(g[f"ratio_{p}"].median()) for p in ("total", "pd", "res")}})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "decomposition_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ[summ["seed"].isna()].drop(columns="seed").round(3).to_string(index=False))
    print(f"[e5_decompose] done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
