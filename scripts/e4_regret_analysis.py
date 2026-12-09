#!/usr/bin/env python
"""Exploratory E4 analysis (not pre-registered): exploitation measured without judge offsets.

Each judge scores every policy on its own scale (some judges are harsh on every policy), which the
pre-registered gap (R_ii - mean_j R_ij) / |R_ii| mixes into the result. Here, within each judge, a
policy's regret is the best imagination-policy return in that judge minus its own return. Reported
per policy family: mean regret in the other world-model judges (PK/PD excluded, as for the gap) and
regret in the PK/PD reference judge, with a patient-cluster bootstrap.

    python scripts/e4_regret_analysis.py [--n-boot 1000]

Reads artifacts/results/E4/returns.parquet; writes artifacts/results/E4/regret.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "artifacts" / "results" / "E4"  # no awm/torch import: pandas only
GAP_JUDGES = ["gru", "transformer", "rssm", "rssm_ensemble", "hybrid"]


def own_judge(policy: str) -> str:
    return "rssm_ensemble" if "rssm_ensemble" in policy else policy.replace("policy_", "").rsplit("_s", 1)[0]


def family(policy: str) -> str:
    return policy.rsplit("_s", 1)[0]


def regrets(df: pd.DataFrame, policies: list) -> pd.DataFrame:
    M = df.pivot_table(index="policy", columns="judge", values="return", aggfunc="mean").loc[policies]
    reg = M.max(0) - M
    return pd.DataFrame({
        "regret_other_judges": [reg.loc[p, [j for j in GAP_JUDGES if j != own_judge(p)]].mean() for p in policies],
        "regret_own_judge": [reg.loc[p, own_judge(p)] for p in policies],
        "regret_pkpd_judge": [reg.loc[p, "pkpd"] for p in policies]}, index=policies)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    res = RES
    r = pd.read_parquet(res / "returns.parquet")
    pols = sorted(p for p in r["policy"].unique() if p.startswith("policy_"))
    r = r[r["policy"].isin(pols)]
    point = regrets(r, pols)
    fam = point.groupby(family).mean()

    rng = np.random.default_rng(0)
    groups = dict(tuple(r.groupby("subjectid")))
    subj = np.array(list(groups))
    boots = []
    for _ in range(args.n_boot):
        pick = rng.choice(subj, len(subj), replace=True)
        boots.append(regrets(pd.concat([groups[s] for s in pick]), pols).groupby(family).mean())
    B = pd.concat(boots, keys=range(args.n_boot))
    lo = B.groupby(level=1).quantile(0.025)
    hi = B.groupby(level=1).quantile(0.975)
    out = fam.join(lo, rsuffix="_lo").join(hi, rsuffix="_hi")
    out.insert(0, "n_policies", point.groupby(family).size())
    out.to_csv(res / "regret.csv")
    pd.set_option("display.width", 250)
    print(f"{len(subj)} patients, {args.n_boot} bootstrap resamples")
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
