#!/usr/bin/env python
"""Report computed effect-site concentrations (awm.pkpd, from delivered doses) against the Orchestra
pump's PPF20_CE / RFTN20_CE tracks (M3). A large error means the pump used a different PK model
(e.g. Marsh for propofol); that is to be noted, not "fixed".

    python scripts/check_pump_ce.py [--split train] [--limit 200]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import data as D  # noqa: E402
from awm import pkpd, utils  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data-version", default=None)
    args = ap.parse_args(argv)

    cs = D.load_split(args.split, data_version=args.data_version, limit=args.limit, with_pk=True)
    pump = D.load_pump_ce(args.data_version)  # validation use only (rule 6)
    pump = pump[pump["caseid"].isin(cs.by_id.keys())]
    rows = []
    for cid, g in pump.groupby("caseid"):
        c = cs[cid]
        g = g.sort_values("step")
        ce = c.pk[:, [pkpd.IDX_CE_P, pkpd.IDX_CE_R]]
        cp = c.pk[:, [0, pkpd.N_PROP]]
        for drug, j, ce_col, cp_col in [("propofol", 0, "ppf_ce", "ppf_cp"), ("remifentanil", 1, "rftn_ce", "rftn_cp")]:
            for kind, ours, col in [("ce", ce[:, j], ce_col), ("cp", cp[:, j], cp_col)]:
                theirs = g[col].to_numpy()
                ok = np.isfinite(theirs) & (theirs > 0.1 * np.nanmax(theirs, initial=0)) & (c.phase[:, 3] > 0.5)
                if ok.sum() < 30:
                    continue
                rel = (ours[ok] - theirs[ok]) / theirs[ok]
                rows.append({"caseid": cid, "drug": drug, "quantity": kind, "n": int(ok.sum()),
                             "median_rel_err": float(np.median(rel)), "median_abs_rel_err": float(np.median(np.abs(rel))),
                             "corr": float(np.corrcoef(ours[ok], theirs[ok])[0, 1]) if ok.sum() > 2 else np.nan})
    df = pd.DataFrame(rows)
    out = utils.results_dir("pkpd_check")
    df.to_csv(out / "pump_ce_comparison.csv", index=False)
    if df.empty:
        print("No evaluable cases (pump Ce/Cp tracks missing).")
        return
    summ = df.groupby(["drug", "quantity"]).agg(cases=("caseid", "nunique"), median_rel_err=("median_rel_err", "median"),
                                                median_abs_rel_err=("median_abs_rel_err", "median"),
                                                median_corr=("corr", "median")).reset_index()
    summ.to_csv(out / "pump_ce_summary.csv", index=False)
    print("Computed (Schnider/Minto via PAS equations) vs pump concentrations, maintenance bins:")
    print(summ.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
