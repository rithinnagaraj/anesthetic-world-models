#!/usr/bin/env python
"""E6: generate one arm of the semi-synthetic dataset in data/semisynth_<arm>/.

    python scripts/generate_semisynth.py --arm a1 [--workers 10] [--limit 20]
    python scripts/generate_semisynth.py --arm a2
    python scripts/generate_semisynth.py --arm b          # needs semisynth_a2 first

Every arm uses the same cohort cases, PAS patients (random PK/PD, seeded by case id), hidden
stimulation and measurement noise. Induction (steps before the first maintenance step) replays the
real recorded doses in every arm. During maintenance the arms differ only in how doses are chosen:

* a1  reactive:   a simulated clinician. Each minute, from the last minute of observed BIS and MAP:
                  propofol = base_p x exp(0.03 (BIS - 45)), remifentanil = base_r x exp(0.02 (MAP - 80))
                  (errors clipped to +-30), x action noise; base = the real case's median maintenance
                  rates, so dose levels match VitalDB. (E4's BC policy was tried first and drifted to
                  1.7x the real propofol and 3.3x the real remifentanil in closed loop.)
* a2  hidden:     as a1, and remifentanil is also multiplied by (1 + 0.3 s(t + 1 min)): the dosing sees the
                  hidden stimulation (like a clinician who sees the surgery), the models do not.
* b   control:    each case gets the maintenance doses of a different a2 case (same split), circularly
                  shifted by a random offset: same dose distribution as a2, unrelated to this patient.

Action noise: multiplicative exp(N(0, 0.1^2)) per drug, redrawn every minute. Observations, masks
(copied from the real case; HR always missing), phase columns and splits follow data/processed, so all
``awm`` code runs with ``--data-version semisynth_<arm>``. The hidden stimulation and noise-free PAS
outputs are written to hidden/ for analysis only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import data as D  # noqa: E402
from awm import pas_env, utils  # noqa: E402

ARMS = {"a1": "simulated clinician reacting to observed BIS/MAP",
        "a2": "a1 + remifentanil that follows the hidden stimulation", "b": "doses swapped from a2"}
ACTION_NOISE_SD, NOISE_HOLD = 0.1, 6
BIS_TARGET, BIS_GAIN = 45.0, 0.03      # propofol x exp(0.03 (BIS - 45))
MAP_TARGET, MAP_GAIN = 80.0, 0.02      # remifentanil x exp(0.02 (MAP - 80))
ERR_CLIP = 30.0
ANTICIPATION_STEPS, ANTICIPATION_GAIN = 6, 0.3
COPY_FILES = ["cohort.parquet", "anchors_e1.parquet", "probe_states.parquet"]


def maintenance_start(c: D.Case) -> int:
    idx = np.flatnonzero(c.phase[:, 3] > 0.5)
    return int(idx[0]) if len(idx) else c.T


def payload(c: D.Case) -> dict:
    m = maintenance_start(c)
    base = np.median(c.act[m:], axis=0) if m < c.T else np.zeros(2, np.float32)
    return {"caseid": c.caseid, "cov_raw": c.cov_raw, "T": c.T, "act": c.act, "mask": c.mask, "maint": m,
            "base": base.astype(np.float64), "opstart": c.opstart_step, "opend": c.opend_step}


def clinician_adjustment(obs: np.ndarray, mask: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Dose multipliers from the last minute of observed BIS / MAP (kept if nothing was observed)."""
    out = prev.copy()
    for j, (target, gain) in enumerate(((BIS_TARGET, BIS_GAIN), (MAP_TARGET, MAP_GAIN))):
        seen = mask[:, j] > 0
        if seen.any():
            err = float(np.clip(obs[seen, j].mean() - target, -ERR_CLIP, ERR_CLIP))
            out[j] = np.exp(gain * err)
    return out


def simulate(payloads: list, arm: str, donor_act: dict | None = None) -> list:
    """Run a group of cases in lockstep. Returns one dict per case."""
    N = len(payloads)
    pats = [pas_env.make_patient(p["cov_raw"], p["caseid"]) for p in payloads]
    stim = [pas_env.stimulation(p["T"], p["opstart"], p["opend"], p["caseid"]) for p in payloads]
    obs_rng = [np.random.default_rng(pas_env._seed(p["caseid"], 2)) for p in payloads]
    act_rng = [np.random.default_rng(pas_env._seed(p["caseid"], 3)) for p in payloads]
    T = np.array([p["T"] for p in payloads])
    Tmax = int(T.max())
    act = np.zeros((N, Tmax, 2), np.float32)
    obs = np.zeros((N, Tmax, 3), np.float32)
    mask = np.zeros((N, Tmax, 3), np.float32)
    true = np.zeros((N, Tmax, 2), np.float32)
    for i, p in enumerate(payloads):
        mask[i, : p["T"], :2] = p["mask"][:, :2]  # HR stays missing
    closed_loop = arm in ("a1", "a2")
    if closed_loop:
        cap = D.Normalizer(D.load_norm_stats(None)).act_scale  # real-data 99.5th percentile rates
        adj = np.ones((N, 2))
        noise = np.ones((N, 2))
    for k in range(Tmax):
        live = np.flatnonzero(T > k)
        if closed_loop:
            for i in live:
                p = payloads[i]
                if k < p["maint"]:
                    continue
                if (k - p["maint"]) % NOISE_HOLD == 0:
                    adj[i] = clinician_adjustment(obs[i, max(0, k - NOISE_HOLD):k], mask[i, max(0, k - NOISE_HOLD):k],
                                                  adj[i])
                    noise[i] = np.exp(act_rng[i].normal(0.0, ACTION_NOISE_SD, 2))
                a = p["base"] * adj[i] * noise[i]
                if arm == "a2":
                    s, _ = stim[i]
                    a[1] *= 1.0 + ANTICIPATION_GAIN * s[min(k + ANTICIPATION_STEPS, p["T"] - 1)]
                act[i, k] = np.minimum(a, cap)
        for i in live:
            p = payloads[i]
            if k < p["maint"]:
                act[i, k] = p["act"][k]
            elif arm == "b":
                act[i, k] = donor_act[p["caseid"]][k - p["maint"]]
            a = np.maximum(act[i, k], 0.0).astype(np.float32)
            act[i, k] = a
            bis, mapv = pas_env.step(pats[i], a, float(p["cov_raw"][3]))
            s, g = stim[i]
            d_bis, d_map = pas_env.disturbance(s[k: k + 1], g)
            ob, om = pas_env.observe(bis, mapv, float(d_bis[0]), float(d_map[0]), obs_rng[i])
            obs[i, k, 0], obs[i, k, 1] = ob * mask[i, k, 0], om * mask[i, k, 1]
            true[i, k] = (bis, mapv)
    out = []
    for i, p in enumerate(payloads):
        s, g = stim[i]
        n = p["T"]
        out.append({"caseid": p["caseid"], "obs": obs[i, :n], "mask": mask[i, :n], "act": act[i, :n],
                    "true": true[i, :n], "s": s.astype(np.float32), "gain": g, "maint": p["maint"]})
    return out


def _worker(args):
    payloads, arm, donor_act = args
    return simulate(payloads, arm, donor_act)


def swap_doses(cases: list, maint: dict, a2_dir: Path, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Arm b: maintenance doses of a random other a2 case of the same split (different patient),
    circularly shifted by a random offset."""
    ts = pd.read_parquet(a2_dir / "timeseries.parquet", columns=["caseid", "step"] + D.ACT)
    a2 = {cid: g.sort_values("step")[D.ACT].to_numpy(np.float32) for cid, g in ts.groupby("caseid")}
    with open(a2_dir / "hidden" / "patients.json", encoding="utf-8") as f:
        a2_maint = {int(k): v["maint"] for k, v in json.load(f).items()}
    rng = np.random.default_rng(seed)
    donor_act, rows = {}, []
    for split in sorted({c.split for c in cases}):
        group = [c for c in cases if c.split == split]
        for c in group:
            L = c.T - maint[c.caseid]
            pool = [d for d in group if d.subjectid != c.subjectid and a2[d.caseid].shape[0] > a2_maint[d.caseid]]
            d = pool[int(rng.integers(len(pool)))]
            seq = a2[d.caseid][a2_maint[d.caseid]:]
            shift = int(rng.integers(len(seq)))
            seq = np.roll(seq, -shift, axis=0)
            donor_act[c.caseid] = np.resize(seq, (max(L, 0), 2)) if L > 0 else np.zeros((0, 2), np.float32)
            rows.append({"caseid": c.caseid, "donor_caseid": d.caseid, "shift_steps": shift})
    return donor_act, pd.DataFrame(rows)


def norm_stats(real: dict, ts: pd.DataFrame, train_ids: set) -> dict:
    tr = ts[ts["caseid"].isin(train_ids)]
    out = json.loads(json.dumps(real))
    for o, m in (("bis", "m_bis"), ("map", "m_map")):
        v = tr.loc[tr[m] == 1, o].to_numpy(np.float64)
        out["obs"][o] = {"mean": round(float(v.mean()), 6), "sd": round(float(v.std()), 6)}
    for a in D.ACT:
        out["act_scale"][a] = round(float(np.percentile(tr[a].to_numpy(np.float64), real["action_percentile"])), 6)
    out["hr_note"] = "HR is never observed in semisynth data; hr stats copied from the real data"
    return out


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None, help="cases per split (quick test)")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args(argv)

    version = f"semisynth_{args.arm}"
    out_dir = utils.data_dir(version)
    real_dir = utils.data_dir(None)
    t0 = time.time()
    cases = []
    for sp in args.splits:
        cases += D.load_split(sp, final=sp == "test", limit=args.limit, with_pk=False).cases
    maint = {c.caseid: maintenance_start(c) for c in cases}
    print(f"[semisynth] arm {args.arm} ({ARMS[args.arm]}): {len(cases)} cases, {args.workers} workers")

    donor_act, donors = None, None
    if args.arm == "b":
        a2_dir = utils.data_dir("semisynth_a2")
        if not (a2_dir / "manifest.json").exists():
            raise SystemExit("Arm b swaps a2 doses: run --arm a2 first.")
        donor_act, donors = swap_doses(cases, maint, a2_dir)

    order = sorted(cases, key=lambda c: c.T)  # similar lengths per group keeps lockstep groups short
    groups = [list(g) for g in np.array_split(np.array(order, dtype=object), min(len(order), args.workers * 4))]
    jobs = [([payload(c) for c in g], args.arm, None if donor_act is None else {c.caseid: donor_act[c.caseid] for c in g})
            for g in groups if g]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n, res in enumerate(ex.map(_worker, jobs), 1):
            results += res
            print(f"[semisynth] {n}/{len(jobs)} groups done ({time.time() - t0:.0f} s)")

    by_id = {c.caseid: c for c in cases}
    ts_parts, hid_parts, meta = [], [], {}
    for r in sorted(results, key=lambda r: r["caseid"]):
        c = by_id[r["caseid"]]
        n = c.T
        df = pd.DataFrame({"caseid": c.caseid, "step": np.arange(n)})
        for j, o in enumerate(D.OBS):
            df[o] = np.where(r["mask"][:, j] > 0, r["obs"][:, j], np.nan).astype(np.float32)
        for j, m in enumerate(D.MASK):
            df[m] = r["mask"][:, j].astype(np.float32)
        for j, a in enumerate(D.ACT):
            df[a] = r["act"][:, j]
        for j, ph in enumerate(D.PHASE):
            df[ph] = c.phase[:, j]
        ts_parts.append(df)
        d_bis, d_map = pas_env.disturbance(r["s"].astype(np.float64), r["gain"])
        hid_parts.append(pd.DataFrame({"caseid": c.caseid, "step": np.arange(n), "stim": r["s"],
                                       "dist_bis": d_bis.astype(np.float32), "dist_map": d_map.astype(np.float32),
                                       "bis_true": r["true"][:, 0], "map_true": r["true"][:, 1]}))
        meta[c.caseid] = {"gain": r["gain"], "maint": r["maint"], "split": c.split}
    ts = pd.concat(ts_parts, ignore_index=True)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "hidden").mkdir(parents=True)
    keep = set(ts["caseid"])
    for fn in COPY_FILES:
        df = pd.read_parquet(real_dir / fn)
        df[df["caseid"].isin(keep)].to_parquet(out_dir / fn, index=False)
    ts.to_parquet(out_dir / "timeseries.parquet", index=False)
    pd.concat(hid_parts, ignore_index=True).to_parquet(out_dir / "hidden" / "stimulation.parquet", index=False)
    with open(out_dir / "hidden" / "patients.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in meta.items()}, f)
    if donors is not None:
        donors.to_parquet(out_dir / "hidden" / "donors.parquet", index=False)
    cohort = pd.read_parquet(out_dir / "cohort.parquet")
    ns = norm_stats(D.load_norm_stats(None), ts, set(cohort.loc[cohort["split"] == "train", "caseid"]))
    with open(out_dir / "norm_stats.json", "w", encoding="utf-8") as f:
        json.dump(ns, f, indent=2, sort_keys=True)
    mt = ts[ts["maintenance"] > 0.5]
    summary = {"maint_mean_bis": round(float(mt.loc[mt["m_bis"] > 0, "bis"].mean()), 2),
               "maint_mean_map": round(float(mt.loc[mt["m_map"] > 0, "map"].mean()), 2),
               "maint_frac_map_lt65": round(float((mt.loc[mt["m_map"] > 0, "map"] < 65).mean()), 3),
               "maint_mean_prop_mgkgh": round(float(mt["prop_mgkgh"].mean()), 3),
               "maint_mean_remi_ugkgmin": round(float(mt["remi_ugkgmin"].mean()), 3)}
    print(f"[semisynth] maintenance summary: {summary}")
    files = COPY_FILES + ["timeseries.parquet", "norm_stats.json"]
    manifest = {
        "data_version": version, "arm": args.arm, "arm_description": ARMS[args.arm],
        "source_data_version": D.current_version(None), "limit": args.limit, "splits": args.splits,
        "clinician": {"bis_target": BIS_TARGET, "bis_gain": BIS_GAIN, "map_target": MAP_TARGET,
                      "map_gain": MAP_GAIN, "err_clip": ERR_CLIP},
        "generation": {"ts_s": pas_env.TS, "random_pkpd": True, "stim_bis": pas_env.STIM_BIS,
                       "stim_map": pas_env.STIM_MAP, "noise_bis_sd": pas_env.NOISE_BIS, "noise_map_sd": pas_env.NOISE_MAP,
                       "action_noise_sd": ACTION_NOISE_SD, "action_noise_hold_steps": NOISE_HOLD,
                       "anticipation_steps": ANTICIPATION_STEPS, "anticipation_gain": ANTICIPATION_GAIN},
        "counts": {"cases": int(len(cohort)), "subjects": int(cohort["subjectid"].nunique()), "steps": int(len(ts))},
        "checksums": {fn: utils.file_sha256(out_dir / fn) for fn in files},
        "seconds": round(time.time() - t0, 1), "summary": summary,
        "map_base": {"mean": pas_env.MAP_BASE_MEAN, "sd": pas_env.MAP_BASE_SD},
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"[semisynth] wrote {out_dir} ({len(cohort)} cases, {len(ts)} steps) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
