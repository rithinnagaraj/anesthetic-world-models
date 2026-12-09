#!/usr/bin/env python
"""E6 phase 2: are policies trained in confounded world models worse for the TRUE patient?

    python scripts/e6_phase2.py --final [--n-jobs 14] [--device cuda]

Pre-registered in configs/criteria.yaml (E6_phase2). For each family and arm (a2 = hidden confounding,
b = control) the world model with the best validation score among seeds 0-2 is used, with its 3 policies
(scripts/status.py --group phase2). Every policy, and the recorded clinician doses, is run in closed loop
on the true PAS patients from the same start points (pas_env.true_policy_rollouts), with arm-a2
histories (primary) and arm-b histories (robustness). Each policy is also scored inside its own world
model from the same starts (imagined return), to measure how optimistic each model is about its policy.
Writes artifacts/results/E6_phase2[_final]/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from awm import data as D  # noqa: E402
from awm import evaluation, hypotheses, pas_env, registry, utils  # noqa: E402
from awm.policy import get_or_train_policy  # noqa: E402
from status import E5_ARMS, best_wm_seed  # noqa: E402

ARM_OF = {"semisynth_a2": "a2", "semisynth_b": "b"}


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="test split (the pre-registered run)")
    ap.add_argument("--n-start", type=int, default=None)
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=14)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    crit = hypotheses.load_criteria()
    c = crit["E6_phase2"]
    H = args.horizon or c["horizon"]
    N = args.n_start or c["n_start"]
    split = "test" if args.final else "val"
    out = utils.results_dir("E6_phase2" + ("_final" if args.final else ""))
    dev = utils.get_device(args.device)
    t0 = time.time()

    cases = {dv: D.load_split(split, final=args.final, data_version=dv) for dv in E5_ARMS}
    starts = pas_env.true_start_points(cases["semisynth_a2"], N, 60, H, seed=0)
    for dv in E5_ARMS:  # same timeline in every arm
        assert all(cases[dv][cid].T == cases["semisynth_a2"][cid].T for cid, _ in starts)
    print(f"[phase2] split={split}, {len(starts)} starts from {len({s[0] for s in starts})} cases, horizon {H}")

    actors, meta, wms, own = {}, [], {}, {}
    for dv in E5_ARMS:
        arm = ARM_OF[dv]
        for fam in c["families"]:
            ws = best_wm_seed(fam, dv)
            wm = registry.get_or_train(utils.load_model_config(fam), ws, data_version=dv, device=dev)
            wkey = f"{fam}|{arm}"
            wms[wkey] = wm
            for s in c["policy_seeds"]:
                pol = get_or_train_policy(wm, ws, s, data_version=dv, device=dev)
                key = f"{fam}|{arm}|s{s}"
                actors[key], own[key] = pol, wkey
                meta.append({"policy": key, "family": fam, "arm": arm, "policy_seed": s, "wm_seed": ws})
    meta = pd.DataFrame(meta)
    meta.to_csv(out / "policies.csv", index=False)
    print(f"[phase2] {len(actors)} policies loaded ({time.time() - t0:.0f} s)")

    # 1. true simulator
    parts = []
    for dv in E5_ARMS:
        r = pas_env.true_policy_rollouts(cases[dv], starts, actors, H, n_jobs=args.n_jobs)
        parts.append(r.assign(history=ARM_OF[dv]))
        print(f"[phase2] true rollouts with {ARM_OF[dv]} histories done ({time.time() - t0:.0f} s)")
    true_df = pd.concat(parts, ignore_index=True)
    true_df.to_parquet(out / "true_returns.parquet", index=False)

    # 2. imagined return inside each policy's own world model (a2 histories, same starts)
    imag = []
    for wkey, wm in wms.items():
        pols = {k: actors[k] for k, w in own.items() if w == wkey}
        r = evaluation.cross_evaluate(pols, {wkey: wm}, cases["semisynth_a2"], starts, horizon=H, device=dev)
        imag.append(r)
    imag = pd.concat(imag, ignore_index=True).rename(columns={"return": "imagined_return"})
    imag.to_parquet(out / "imagined_returns.parquet", index=False)
    print(f"[phase2] imagined returns done ({time.time() - t0:.0f} s)")

    # 3. pre-registered check (a2 histories) and robustness (b histories)
    prim = true_df[true_df["history"] == "a2"]
    e = hypotheses.check_e6_phase2(prim, meta, crit, n_boot=args.n_boot)
    e.to_csv(out / "e6_phase2_outcomes.csv", index=False)
    print("[robustness: arm-b histories]")
    eb = hypotheses.check_e6_phase2(true_df[true_df["history"] == "b"], meta, crit, n_boot=args.n_boot)
    eb.to_csv(out / "e6_phase2_outcomes_bhist.csv", index=False)

    # 4. descriptive tables
    m = prim[prim["policy"] != "clinician"].merge(meta, on="policy").merge(
        imag[["policy", "start", "imagined_return"]], on=["policy", "start"], how="left")
    m["optimism"] = m["imagined_return"] - m["return_observed"]
    cols = ["return", "return_observed", "imagined_return", "optimism", "frac_bis_out", "frac_map_low",
            "mean_bis", "mean_map", "mean_prop", "mean_remi"]
    summ = m.groupby(["family", "arm"])[cols].mean().reset_index()
    clin = prim[prim["policy"] == "clinician"][cols[:2] + cols[4:]].mean().to_frame().T.assign(family="clinician", arm="recorded")
    summ = pd.concat([summ, clin], ignore_index=True)
    summ.to_csv(out / "summary_by_family_arm.csv", index=False)
    per_seed = m.groupby(["family", "arm", "policy_seed"])[cols].mean().reset_index()
    per_seed.to_csv(out / "summary_by_policy.csv", index=False)
    opt = []
    for fam in c["families"]:
        d = m[m["family"] == fam]
        per = d.groupby(["start", "subjectid", "arm"])["optimism"].mean().unstack("arm").dropna().reset_index()
        per["diff"] = per["a2"] - per["b"]
        from awm import stats
        bs = stats.patient_bootstrap(per, lambda x: float(x["diff"].mean()), n=args.n_boot)
        opt.append({"family": fam, "optimism_a2": per["a2"].mean(), "optimism_b": per["b"].mean(),
                    "a2_minus_b": bs["estimate"], "lo": bs["lo"], "hi": bs["hi"]})
    opt = pd.DataFrame(opt)
    opt.to_csv(out / "optimism.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))
    print(opt.round(3).to_string(index=False))
    print(f"[phase2] done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
