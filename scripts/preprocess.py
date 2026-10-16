#!/usr/bin/env python
"""The single VitalDB data pipeline (implementation plan, Step 1).

    python scripts/preprocess.py --config configs/data.yaml --workers 8 [--limit 50]

This is the only code that touches raw VitalDB. It is resumable (cached raw cases are skipped) and
deterministic (re-running produces byte-identical outputs). The network-free core,
:func:`run_pipeline`, takes the metadata tables and a raw-case loader so tests can drive it with
synthetic cases.
"""
from __future__ import annotations

import argparse
import io
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from awm import utils  # noqa: E402

OBS_COLS = ["bis", "map", "hr"]
MASK_COLS = ["m_bis", "m_map", "m_hr"]
ACT_COLS = ["prop_mgkgh", "remi_ugkgmin"]
PHASE_COLS = ["t_since_anestart", "post_incision", "t_since_opstart", "maintenance"]
PUMP_COLS = ["ppf_cp", "ppf_ce", "rftn_cp", "rftn_ce"]
COHORT_COLS = ["caseid", "subjectid", "split", "age", "sex", "height", "weight", "asa",
               "anestart", "opstart", "opend", "aneend", "map_source", "n_steps", "crop_start_s"]


def _enable_system_certs() -> None:
    """Use the OS certificate store when available (machines with TLS-inspecting proxies)."""
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


# ============================================================================ 1-2. metadata

def fetch_metadata(cfg: dict, raw_dir: Path, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for key, fname in [("cases_url", "cases.csv"), ("trks_url", "trks.csv")]:
        path = raw_dir / fname
        if refresh or not path.exists():
            import urllib.request

            with urllib.request.urlopen(cfg["api"][key], timeout=120) as resp:
                payload = resp.read()
            if payload[:2] == b"\x1f\x8b":
                import gzip

                payload = gzip.decompress(payload)
            df = pd.read_csv(io.BytesIO(payload))
            df.to_csv(path, index=False)
        out.append(pd.read_csv(path))
    return out[0], out[1]


def volatile_track_names(trks: pd.DataFrame) -> list[str]:
    names = trks["tname"].astype(str).unique()
    return sorted(n for n in names if "SEVO" in n.upper() or "DES" in n.upper())


@dataclass
class Flow:
    rows: list = field(default_factory=list)

    def add(self, step: str, df: pd.DataFrame) -> None:
        self.rows.append({"step": step, "n_cases": int(df["caseid"].nunique()),
                          "n_subjects": int(df["subjectid"].nunique())})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["step", "n_cases", "n_subjects"])


def select_candidates(cases: pd.DataFrame, trks: pd.DataFrame, cfg: dict, flow: Flow) -> pd.DataFrame:
    """Metadata-only filters (Step 2)."""
    f = cfg["filters"]
    t = cfg["tracks"]
    df = cases.sort_values("caseid").reset_index(drop=True)
    flow.add("all_cases", df)
    df = df[df["ane_type"].astype(str) == f["ane_type"]]
    flow.add("general_anesthesia", df)
    dur = (df["aneend"] - df["anestart"]) / 60.0
    df = df[dur >= f["min_anesthesia_min"]]
    flow.add(f"anesthesia_ge_{f['min_anesthesia_min']}min", df)
    if f.get("require_phase_markers", True):
        ok = df[["anestart", "opstart", "opend", "aneend"]].notna().all(axis=1)
        ok &= (df["anestart"] <= df["opstart"]) & (df["opstart"] < df["opend"]) & (df["opend"] <= df["aneend"])
        df = df[ok]
        flow.add("phase_markers_present", df)
    if f.get("require_covariates", True):
        ok = df[["age", "sex", "height", "weight"]].notna().all(axis=1) & (df["weight"] > 0) & (df["height"] > 0)
        df = df[ok]
        flow.add("covariates_present", df)

    have = trks.groupby("caseid")["tname"].apply(set)
    def has_all(cid: int) -> bool:
        s = have.get(cid, set())
        return (t["bis"] in s and t["sqi"] in s and t["hr"] in s
                and (t["ppf_rate"] in s or t["ppf_vol"] in s)
                and (t["rftn_rate"] in s or t["rftn_vol"] in s)
                and (t["art_mbp"] in s or t["nibp_mbp"] in s))
    df = df[df["caseid"].map(has_all)]
    flow.add("required_tracks_present", df)
    return df.reset_index(drop=True)


# ============================================================================ 3. download

def download_tracks(cfg: dict) -> list[str]:
    return list(dict.fromkeys(list(cfg["tracks"].values()) + list(cfg["volatile_tracks"])))


def raw_case_path(raw_dir: Path, caseid: int) -> Path:
    return raw_dir / "cases" / f"{int(caseid)}.parquet"


def download_case(caseid: int, cfg: dict, raw_dir: Path) -> Path:
    import vitaldb

    path = raw_case_path(raw_dir, caseid)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tracks = download_tracks(cfg)
    last_err = None
    for attempt in range(cfg["download"]["retries"]):
        try:
            arr = vitaldb.load_case(int(caseid), tracks, cfg["raw_interval_s"])
            if arr is None or len(arr) == 0:
                raise RuntimeError("empty case")
            df = pd.DataFrame(np.asarray(arr, dtype=np.float32), columns=tracks)
            tmp = path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(path)
            return path
        except Exception as e:  # network errors, API hiccups
            last_err = e
            time.sleep(cfg["download"]["backoff_s"] * (attempt + 1))
    raise RuntimeError(f"case {caseid}: download failed after retries: {last_err}")


def download_all(caseids: list[int], cfg: dict, raw_dir: Path, workers: int) -> dict[int, str]:
    """Returns {caseid: error} for failed downloads."""
    errors: dict[int, str] = {}
    todo = [c for c in caseids if not raw_case_path(raw_dir, c).exists()]
    print(f"[download] {len(caseids) - len(todo)} cached, {len(todo)} to fetch")
    if not todo:
        return errors
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_case, c, cfg, raw_dir): c for c in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            c = futs[fut]
            try:
                fut.result()
            except Exception as e:
                errors[c] = str(e)
            if i % 50 == 0 or i == len(todo):
                print(f"[download] {i}/{len(todo)} done, {len(errors)} failed", flush=True)
    return errors


# ============================================================================ 4-9. per-case processing

def _ffill(x: np.ndarray, limit: int | None = None) -> np.ndarray:
    s = pd.Series(x)
    return s.ffill(limit=limit).to_numpy()


def _new_readings(x: np.ndarray) -> np.ndarray:
    """True where a held track carries a new value. Solar8000 re-sends the last NIBP cuff reading every
    2 s, so only the first sample of each run of identical values is a measurement (two consecutive
    identical cuff readings are merged, which is rare)."""
    out = np.zeros(len(x), dtype=bool)
    idx = np.flatnonzero(np.isfinite(x))
    if len(idx):
        v = x[idx]
        out[idx] = np.concatenate([[True], v[1:] != v[:-1]])
    return out


def _bin_median(x: np.ndarray, valid: np.ndarray, nb: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    v = np.where(valid, x, np.nan)[: nb * w].reshape(nb, w)
    has = np.isfinite(v).any(axis=1)
    med = np.full(nb, np.nan, dtype=np.float64)
    if has.any():
        med[has] = np.nanmedian(v[has], axis=1)
    return med, has


def _bin_amounts(vol: np.ndarray | None, rate: np.ndarray | None, s0: int, nb: int, w: int,
                 conc: float, max_ml_per_bin: float = np.inf, bolus_factor: float = 3.0) -> dict:
    """Drug amount per bin (mg or ug) from the cumulative volume track, falling back to rate when the
    volume difference is missing, negative (syringe change / reset) or larger than the pump can
    deliver in one bin (counter jumps)."""
    n = s0 + nb * w
    rate_f = np.zeros(n) if rate is None else np.nan_to_num(_ffill(rate[:n]), nan=0.0)
    rate_win = rate_f[s0:n].reshape(nb, w)
    amt_rate_ml = rate_win.sum(axis=1) / 3600.0  # mL/h * 1 s per sample
    if vol is not None and np.isfinite(vol[:n]).any():
        vol_f = _ffill(vol[:n])
        ends = s0 + (np.arange(nb) + 1) * w - 1
        starts = ends - w
        v_end = vol_f[ends]
        v_start = np.where(starts >= 0, vol_f[np.clip(starts, 0, None)], np.nan)
        amt_vol_ml = v_end - v_start
    else:
        amt_vol_ml = np.full(nb, np.nan)
    finite = np.isfinite(amt_vol_ml)
    jump = finite & (amt_vol_ml > max_ml_per_bin)
    use_vol = finite & (amt_vol_ml >= 0) & ~jump
    amt_ml = np.where(use_vol, amt_vol_ml, amt_rate_ml)
    # Bolus-free bins: infusing, and the rate over this bin and the previous one stays below
    # bolus_factor x the case's median non-zero rate (Orchestra boluses appear as rate spikes).
    stable = np.zeros(nb, dtype=bool)
    pos = rate_win[rate_win > 0]
    if nb > 1 and len(pos):
        thr = bolus_factor * np.median(pos)
        peak = rate_win.max(axis=1)
        prev_peak = np.concatenate([[np.inf], peak[:-1]])
        stable = (rate_win.min(axis=1) > 0) & (peak <= thr) & (prev_peak <= thr)
    stable &= use_vol
    return {"amount": amt_ml * conc, "amount_rate": amt_rate_ml * conc, "amount_vol": amt_vol_ml * conc,
            "used_vol": use_vol, "stable": stable, "n_vol_jumps": int(jump.sum())}


def process_case(raw: pd.DataFrame, row: pd.Series, cfg: dict) -> dict:
    """Steps 4-9 for one case. Returns {'excluded': reason} or the processed tables."""
    t = cfg["tracks"]
    f = cfg["filters"]
    mk = cfg["masking"]
    w = int(cfg["dt_s"] // cfg["raw_interval_s"])
    n = len(raw)
    col = lambda name: raw[name].to_numpy(dtype=np.float64) if name in raw.columns and raw[name].notna().any() else None

    # 5. crop to anestart..aneend, clipped to the recording
    s0 = int(max(0, np.ceil(row["anestart"])))
    s1 = int(min(n, np.floor(row["aneend"])))
    nb = (s1 - s0) // w
    if nb * cfg["dt_s"] < f["min_anesthesia_min"] * 60:
        return {"excluded": "recording_too_short"}
    e = s0 + nb * w
    sl = slice(s0, e)

    # 4a. volatile agents
    for name in cfg["volatile_tracks"]:
        v = col(name)
        if v is not None and np.sum(v[sl] > cfg["volatile_threshold_pct"]) >= cfg["volatile_min_samples"]:
            return {"excluded": "volatile_agent"}

    # 6. masks at 1 s
    bis, sqi, hr = col(t["bis"]), col(t["sqi"]), col(t["hr"])
    if bis is None or hr is None:
        return {"excluded": "missing_signal"}
    sqi_f = _ffill(sqi, limit=mk["sqi_ffill_s"]) if sqi is not None else np.full(n, np.nan)
    bis_ok = np.isfinite(bis) & (sqi_f >= mk["sqi_min"]) & (bis >= mk["bis_range"][0]) & (bis <= mk["bis_range"][1])
    hr_ok = np.isfinite(hr) & (hr >= mk["hr_range"][0]) & (hr <= mk["hr_range"][1])

    def map_ok(x):
        return np.isfinite(x) & (x >= mk["map_range"][0]) & (x <= mk["map_range"][1])

    art, nibp = col(t["art_mbp"]), col(t["nibp_mbp"])
    map_source, mapv = None, None
    if art is not None:
        a_ok = map_ok(art)
        a_med, a_has = _bin_median(art[sl], a_ok[sl], nb, w)
        if a_has.mean() >= f["art_min_valid_frac"]:
            map_source, mapv = "art", art
    if map_source is None and not f.get("art_only", False) and nibp is not None and (map_ok(nibp) & _new_readings(nibp))[sl].any():
        map_source, mapv = "nibp", nibp
    if map_source is None:
        return {"excluded": "no_valid_map"}

    # 7. 10 s bins
    bis_b, m_bis = _bin_median(bis[sl], bis_ok[sl], nb, w)
    map_valid = map_ok(mapv)
    if map_source == "nibp":
        map_valid &= _new_readings(mapv)
    map_b, m_map = _bin_median(mapv[sl], map_valid[sl], nb, w)
    hr_b, m_hr = _bin_median(hr[sl], hr_ok[sl], nb, w)

    # 8. actions
    weight = float(row["weight"])
    c = cfg["concentrations"]
    ac = cfg["actions"]
    max_ml = ac["max_pump_rate_ml_h"] * cfg["dt_s"] / 3600.0
    prop = _bin_amounts(col(t["ppf_vol"]), col(t["ppf_rate"]), s0, nb, w, c["propofol_mg_per_ml"], max_ml,
                        ac["bolus_rate_factor"])
    remi = _bin_amounts(col(t["rftn_vol"]), col(t["rftn_rate"]), s0, nb, w, c["remifentanil_ug_per_ml"], max_ml,
                        ac["bolus_rate_factor"])
    per_h = 3600.0 / cfg["dt_s"]
    per_min = 60.0 / cfg["dt_s"]
    prop_mgkgh = prop["amount"] / weight * per_h
    remi_ugkgmin = remi["amount"] / weight * per_min

    # 4b. signal-level filters
    min_bins = f["min_drug_infusion_min"] * 60 / cfg["dt_s"]
    if (prop_mgkgh > 0).sum() < min_bins or (remi_ugkgmin > 0).sum() < min_bins:
        return {"excluded": "drug_infusion_too_short"}
    if m_bis.mean() < f["min_valid_bis_frac"]:
        return {"excluded": "bis_mostly_invalid"}

    # 9. phase features (minutes from anestart)
    steps = np.arange(nb)
    t_abs = s0 + steps * cfg["dt_s"]
    ph = cfg["phase"]
    t_since_anestart = (t_abs - row["anestart"]) / 60.0
    post = (t_abs >= row["opstart"]).astype(np.int8)
    t_since_opstart = np.where(post == 1, (t_abs - row["opstart"]) / 60.0, 0.0)
    maint = ((t_abs >= row["anestart"] + ph["maintenance_start_min"] * 60) & (t_abs < row["opend"])).astype(np.int8)

    ts = pd.DataFrame({
        "caseid": np.full(nb, int(row["caseid"]), dtype=np.int32),
        "step": steps.astype(np.int32),
        "t_min": (t_abs / 60.0).astype(np.float32),
        "bis": bis_b.astype(np.float32), "map": map_b.astype(np.float32), "hr": hr_b.astype(np.float32),
        "m_bis": m_bis.astype(np.int8), "m_map": m_map.astype(np.int8), "m_hr": m_hr.astype(np.int8),
        "prop_mgkgh": prop_mgkgh.astype(np.float32), "remi_ugkgmin": remi_ugkgmin.astype(np.float32),
        "t_since_anestart": t_since_anestart.astype(np.float32), "post_incision": post,
        "t_since_opstart": t_since_opstart.astype(np.float32), "maintenance": maint,
    })
    pump = {"caseid": ts["caseid"], "step": ts["step"]}
    for key in PUMP_COLS:
        v = col(t[key])
        if v is None:
            pump[key] = np.full(nb, np.nan, dtype=np.float32)
        else:
            med, _ = _bin_median(v[sl], np.isfinite(v[sl]), nb, w)
            pump[key] = med.astype(np.float32)

    def agreement(d):
        s = d["stable"]
        if s.sum() < 6:
            return np.nan, int(s.sum())
        ar = d["amount_rate"][s].sum()
        return (float(abs(d["amount_vol"][s].sum() / ar - 1.0)) if ar > 0 else np.nan), int(s.sum())

    prop_dis, prop_n = agreement(prop)
    remi_dis, remi_n = agreement(remi)
    info = {
        "caseid": int(row["caseid"]), "map_source": map_source, "n_steps": int(nb), "crop_start_s": s0,
        "prop_vol_rate_disagreement": prop_dis, "prop_stable_bins": prop_n,
        "remi_vol_rate_disagreement": remi_dis, "remi_stable_bins": remi_n,
        "prop_frac_vol_based": float(prop["used_vol"].mean()), "remi_frac_vol_based": float(remi["used_vol"].mean()),
        "prop_vol_jumps": prop["n_vol_jumps"], "remi_vol_jumps": remi["n_vol_jumps"],
    }
    return {"timeseries": ts, "pump": pd.DataFrame(pump), "info": info}


# ============================================================================ 10-12. splits, stats, eval sets

def make_splits(cohort: pd.DataFrame, cfg: dict) -> pd.Series:
    sp = cfg["split"]
    subjects = np.sort(cohort["subjectid"].unique())
    rng = np.random.default_rng(sp["seed"])
    perm = rng.permutation(subjects)
    n = len(perm)
    n_train = int(round(sp["train"] * n))
    n_val = int(round(sp["val"] * n))
    lab = {}
    for i, s in enumerate(perm):
        lab[s] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return cohort["subjectid"].map(lab)


def compute_norm_stats(cohort: pd.DataFrame, ts: pd.DataFrame, cfg: dict) -> dict:
    """Normalization statistics from training cases only."""
    train_ids = set(cohort.loc[cohort["split"] == "train", "caseid"])
    tr = ts[ts["caseid"].isin(train_ids)]
    trc = cohort[cohort["split"] == "train"]
    stats = {"obs": {}, "act_scale": {}, "cov": {}}
    for o, m in zip(OBS_COLS, MASK_COLS):
        v = tr.loc[tr[m] == 1, o].to_numpy(dtype=np.float64)
        stats["obs"][o] = {"mean": round(float(v.mean()), 6), "sd": round(float(v.std()), 6)}
    q = cfg["normalization"]["action_percentile"]
    for a in ACT_COLS:
        v = tr[a].to_numpy(dtype=np.float64)
        stats["act_scale"][a] = round(float(np.percentile(v, q)), 6)
    for cname in ["age", "height", "weight", "asa"]:
        v = trc[cname].astype(float)
        v = v[np.isfinite(v)]
        stats["cov"][cname] = {"mean": round(float(v.mean()), 6), "sd": round(float(max(v.std(), 1e-6)), 6)}
    stats["n_train_cases"] = int(len(trc))
    stats["action_percentile"] = q
    return stats


def build_eval_sets(cohort: pd.DataFrame, ts: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = cfg["eval_sets"]
    hist, hor = ev["history_steps"], ev["horizon_steps"]
    rng = np.random.default_rng(ev["seed"])
    anchors, probes = [], []
    post_off = cfg["phase"]["post_incision_offset_min"] * 60
    by_case = {cid: g for cid, g in ts.groupby("caseid", sort=True)}
    for split in ["val", "test"]:
        cs = cohort[cohort["split"] == split].sort_values("caseid")
        cand_by_case = {}
        for _, row in cs.iterrows():
            g = by_case[row["caseid"]]
            n = len(g)
            maint = np.flatnonzero(g["maintenance"].to_numpy() == 1)
            if len(maint) == 0:
                continue
            for a in range(int(maint[0]), int(maint[-1]) + 1, ev["anchor_stride"]):
                if a >= hist - 1 and a + hor <= n - 1:
                    anchors.append((int(row["caseid"]), a, split))
            bis = g["bis"].to_numpy()
            ok = ((g["maintenance"].to_numpy() == 1) & (g["m_bis"].to_numpy() == 1) & (g["m_map"].to_numpy() == 1)
                  & (bis >= ev["probe_bis_range"][0]) & (bis <= ev["probe_bis_range"][1])
                  & (np.arange(n) >= ev["probe_history_steps"] - 1))
            idx = np.flatnonzero(ok)
            if len(idx):
                cand_by_case[int(row["caseid"])] = idx
        # Two-stage sampling (case, then step) spreads probes over patients.
        cids = np.array(sorted(cand_by_case))
        used: dict[int, set] = {c: set() for c in cids}
        n_target = min(ev["n_probes"], int(sum(len(v) for v in cand_by_case.values())))
        while len([1 for c in used for _ in used[c]]) < n_target:
            c = int(rng.choice(cids))
            free = np.setdiff1d(cand_by_case[c], np.fromiter(used[c], dtype=np.int64, count=len(used[c])))
            if len(free) == 0:
                continue
            used[c].add(int(rng.choice(free)))
        crow = cohort.set_index("caseid")
        for c in cids:
            for s in sorted(used[c]):
                r = crow.loc[c]
                t_abs = r["crop_start_s"] + s * cfg["dt_s"]
                stratum = ("pre_incision" if t_abs < r["opstart"] else
                           "peri_incision" if t_abs < r["opstart"] + post_off else "post_incision")
                probes.append((int(c), int(s), split, stratum))
    a_df = pd.DataFrame(anchors, columns=["caseid", "step", "split"]).astype({"caseid": np.int32, "step": np.int32})
    p_df = pd.DataFrame(probes, columns=["caseid", "step", "split", "stratum"])
    p_df = p_df.sort_values(["split", "caseid", "step"]).reset_index(drop=True)
    p_df.insert(0, "probe_id", np.arange(len(p_df), dtype=np.int32))
    p_df = p_df.astype({"caseid": np.int32, "step": np.int32})
    return a_df, p_df


# ============================================================================ pipeline core

def run_pipeline(cases: pd.DataFrame, trks: pd.DataFrame, load_raw: Callable[[int], pd.DataFrame | None],
                 cfg: dict, out_dir: Path, limit: int | None = None,
                 download: Callable[[list[int]], dict] | None = None, extra_manifest: dict | None = None) -> dict:
    """Run steps 2 and 4-13 and write every output file. ``load_raw(caseid)`` returns the cached
    1 s DataFrame (track names as columns) or None if unavailable."""
    out_dir.mkdir(parents=True, exist_ok=True)
    flow = Flow()
    cand = select_candidates(cases, trks, cfg, flow)
    if limit:
        cand = cand.head(limit)
        flow.add(f"limit_{limit}", cand)
    dl_errors = download([int(c) for c in cand["caseid"]]) if download else {}

    infos, ts_parts, pump_parts, excluded = [], [], [], []
    stage_order = ["download_failed", "recording_too_short", "missing_signal", "no_valid_map", "volatile_agent",
                   "drug_infusion_too_short", "bis_mostly_invalid"]
    reasons: dict[int, str] = {}
    for _, row in cand.iterrows():
        cid = int(row["caseid"])
        raw = None if cid in dl_errors else load_raw(cid)
        if raw is None:
            reasons[cid] = "download_failed"
            continue
        res = process_case(raw, row, cfg)
        if "excluded" in res:
            reasons[cid] = res["excluded"]
            continue
        infos.append(res["info"])
        ts_parts.append(res["timeseries"])
        pump_parts.append(res["pump"])
    remaining = cand
    for stage in stage_order:
        remaining = remaining[remaining["caseid"].map(lambda c: reasons.get(int(c)) != stage)]
        flow.add(f"after_{stage}", remaining)
    excluded = pd.DataFrame(sorted(reasons.items()), columns=["caseid", "reason"])
    if not infos:
        raise RuntimeError("No case survived the filters; see cohort_flow.")

    info = pd.DataFrame(infos).sort_values("caseid").reset_index(drop=True)
    cohort = cand.merge(info, on="caseid", how="inner").sort_values("caseid").reset_index(drop=True)
    cohort["split"] = make_splits(cohort, cfg)
    cohort["sex"] = cohort["sex"].astype(str)
    cohort["asa"] = pd.to_numeric(cohort["asa"], errors="coerce").fillna(2).astype(float)
    ts = pd.concat(ts_parts, ignore_index=True).sort_values(["caseid", "step"]).reset_index(drop=True)
    pump = pd.concat(pump_parts, ignore_index=True).sort_values(["caseid", "step"]).reset_index(drop=True)

    norm = compute_norm_stats(cohort, ts, cfg)
    anchors, probes = build_eval_sets(cohort, ts, cfg)

    # ---- write
    cohort_out = cohort[COHORT_COLS + [c for c in info.columns if c not in COHORT_COLS]].copy()
    cohort_out.to_parquet(out_dir / "cohort.parquet", index=False)
    ts.to_parquet(out_dir / "timeseries.parquet", index=False)
    pump.to_parquet(out_dir / "pump_ce.parquet", index=False)
    with open(out_dir / "norm_stats.json", "w", encoding="utf-8") as fh:
        json.dump(norm, fh, indent=2, sort_keys=True)
    anchors.to_parquet(out_dir / "anchors_e1.parquet", index=False)
    probes.to_parquet(out_dir / "probe_states.parquet", index=False)
    flow_df = flow.frame()
    flow_df.to_csv(out_dir / "cohort_flow.csv", index=False, lineterminator="\n")
    excluded.to_csv(out_dir / "excluded_cases.csv", index=False, lineterminator="\n")

    qc = qc_report(cohort_out, ts, flow_df, excluded, anchors, probes, norm, cfg,
                   volatile_track_names(trks), dl_errors)
    (out_dir / "qc_report.md").write_text(qc, encoding="utf-8", newline="\n")

    files = ["cohort.parquet", "timeseries.parquet", "pump_ce.parquet", "norm_stats.json", "anchors_e1.parquet",
             "probe_states.parquet", "cohort_flow.csv", "excluded_cases.csv", "qc_report.md"]
    manifest = {
        "data_version": cfg["data_version"],
        "config_hash": utils.config_hash(cfg),
        "limit": limit,
        "git_commit": _git_commit(),
        "versions": _versions(),
        "seeds": {"split": cfg["split"]["seed"], "eval_sets": cfg["eval_sets"]["seed"]},
        "counts": {"cases": int(len(cohort_out)), "subjects": int(cohort_out["subjectid"].nunique()),
                   "steps": int(len(ts)), "anchors": int(len(anchors)), "probes": int(len(probes))},
        "checksums": {fn: utils.file_sha256(out_dir / fn) for fn in files},
        **(extra_manifest or {}),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    return {"cohort": cohort_out, "timeseries": ts, "flow": flow_df, "manifest": manifest}


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _versions() -> dict:
    v = {"python": platform.python_version()}
    for mod in ["numpy", "pandas", "pyarrow", "vitaldb"]:
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = "unavailable"
    return v


# ============================================================================ 13. QC report

def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(x) if isinstance(x, float) else str(x) for x in r.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def qc_report(cohort, ts, flow_df, excluded, anchors, probes, norm, cfg, volatile_names, dl_errors) -> str:
    tol = cfg["actions"]["vol_rate_tolerance"]
    parts = [f"# QC report — VitalDB cohort {cfg['data_version']}", ""]
    mono = bool((flow_df["n_cases"].diff().fillna(0) <= 0).all())
    parts += ["## Cohort flow", "", _md_table(flow_df), "", f"Counts decrease monotonically: **{mono}**", ""]
    parts += ["## Exclusions after download", "",
              _md_table(excluded["reason"].value_counts().rename_axis("reason").reset_index(name="n_cases"))
              if len(excluded) else "None.", ""]
    if dl_errors:
        parts += [f"Download failures: {len(dl_errors)} (first 10: {sorted(dl_errors)[:10]})", ""]
    sp = cohort.groupby("split").agg(n_cases=("caseid", "nunique"), n_subjects=("subjectid", "nunique"))
    parts += ["## Splits", "", _md_table(sp.reset_index()), ""]
    overlap = cohort.groupby("subjectid")["split"].nunique().max()
    parts += [f"Max splits per subject: **{overlap}** (must be 1)", ""]
    parts += ["## MAP source", "", _md_table(cohort["map_source"].value_counts().rename_axis("map_source")
                                             .reset_index(name="n_cases")), ""]
    ts_s = ts.merge(cohort[["caseid", "split"]], on="caseid")
    miss = ts_s.groupby("split")[["m_bis", "m_map", "m_hr"]].mean().rsub(1.0).reset_index()
    miss.columns = ["split", "missing_bis", "missing_map", "missing_hr"]
    parts += ["## Missingness (fraction of 10 s bins)", "", _md_table(miss), ""]
    desc = []
    for c, m in [("bis", "m_bis"), ("map", "m_map"), ("hr", "m_hr")]:
        v = ts.loc[ts[m] == 1, c]
        desc.append({"signal": c, "mean": float(v.mean()), "sd": float(v.std()), "p1": float(v.quantile(.01)),
                     "p50": float(v.median()), "p99": float(v.quantile(.99))})
    for c in ACT_COLS:
        v = ts[c]
        desc.append({"signal": c, "mean": float(v.mean()), "sd": float(v.std()), "p1": float(v.quantile(.01)),
                     "p50": float(v.median()), "p99": float(v.quantile(.99))})
    parts += ["## Distributions (valid bins)", "", _md_table(pd.DataFrame(desc)), ""]
    parts += ["## Normalization statistics (training split only)", "", "```json",
              json.dumps(norm, indent=2, sort_keys=True), "```", ""]
    # volume vs rate agreement
    rows = []
    for drug in ["prop", "remi"]:
        d = cohort[f"{drug}_vol_rate_disagreement"]
        ok = d.dropna()
        rows.append({"drug": drug, "cases_evaluable": int(len(ok)), "median_disagreement": float(ok.median()) if len(ok) else float("nan"),
                     "frac_within_tol": float((ok <= tol).mean()) if len(ok) else float("nan")})
    agree = pd.DataFrame(rows)
    parts += [f"## Volume- vs rate-based drug amounts (stable bins; tolerance {tol:.0%})", "", _md_table(agree), ""]
    need = cfg["actions"]["vol_rate_min_case_frac"]
    passed = bool((agree["frac_within_tol"].fillna(0) >= need).all())
    parts += [f"At least {need:.0%} of evaluable cases within tolerance for both drugs: **{passed}**", ""]
    exc = cohort.loc[(cohort["prop_vol_rate_disagreement"] > tol) | (cohort["remi_vol_rate_disagreement"] > tol),
                     ["caseid", "prop_vol_rate_disagreement", "remi_vol_rate_disagreement"]]
    parts += ["Exceptions:", "", _md_table(exc) if len(exc) else "None.", ""]
    parts += [f"Volume-counter jumps replaced by rate-based amounts: propofol {int(cohort['prop_vol_jumps'].sum())} bins "
              f"in {int((cohort['prop_vol_jumps'] > 0).sum())} cases; remifentanil {int(cohort['remi_vol_jumps'].sum())} "
              f"bins in {int((cohort['remi_vol_jumps'] > 0).sum())} cases.", ""]
    parts += ["## Evaluation sets", "", f"E1 anchors: {len(anchors)} "
              f"({anchors.groupby('split').size().to_dict() if len(anchors) else {}})", "",
              f"E2 probe states: {len(probes)} "
              f"({probes.groupby(['split', 'stratum']).size().to_dict() if len(probes) else {}})", ""]
    parts += ["## Volatile-agent track names in the VitalDB track list", "",
              "Confirm `volatile_tracks` in data.yaml against this list:", "",
              ", ".join(f"`{n}`" for n in volatile_names) or "None found.", ""]
    return "\n".join(parts)


# ============================================================================ CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N candidate cases")
    ap.add_argument("--refresh-metadata", action="store_true")
    ap.add_argument("--out", default=None, help="override output directory")
    args = ap.parse_args(argv)

    _enable_system_certs()
    cfg = utils.load_yaml(args.config)
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    out_dir = Path(args.out) if args.out else ROOT / cfg["paths"]["processed_dir"]

    cases, trks = fetch_metadata(cfg, raw_dir, refresh=args.refresh_metadata)
    vol = volatile_track_names(trks)
    print(f"[metadata] {len(cases)} cases, {trks['tname'].nunique()} distinct track names")
    print(f"[metadata] track names containing SEVO or DES: {vol}")
    missing = [n for n in cfg["volatile_tracks"] if n not in set(vol)]
    if missing:
        print(f"[metadata] WARNING: configured volatile tracks not in the track list: {missing}")

    def load_raw(cid: int):
        p = raw_case_path(raw_dir, cid)
        return pd.read_parquet(p) if p.exists() else None

    res = run_pipeline(cases, trks, load_raw, cfg, out_dir, limit=args.limit,
                       download=lambda ids: download_all(ids, cfg, raw_dir, args.workers))
    print(res["flow"].to_string(index=False))
    print(f"[done] wrote {out_dir} — {res['manifest']['counts']}")


if __name__ == "__main__":
    main()
