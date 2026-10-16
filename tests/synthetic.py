"""Synthetic VitalDB-shaped cases for tests (no network).

Each case has 1 s tracks named like VitalDB's, Orchestra pump tracks sampled every 2 s, a hidden
propofol bolus visible only in the cumulative-volume track, a low-SQI period, incision stimulation,
and BIS/MAP generated from the PK/PD equations plus noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from awm import pkpd

T = {
    "bis": "BIS/BIS", "sqi": "BIS/SQI", "ppf_rate": "Orchestra/PPF20_RATE", "ppf_vol": "Orchestra/PPF20_VOL",
    "rftn_rate": "Orchestra/RFTN20_RATE", "rftn_vol": "Orchestra/RFTN20_VOL", "art_mbp": "Solar8000/ART_MBP",
    "nibp_mbp": "Solar8000/NIBP_MBP", "hr": "Solar8000/HR", "ppf_cp": "Orchestra/PPF20_CP",
    "ppf_ce": "Orchestra/PPF20_CE", "rftn_cp": "Orchestra/RFTN20_CP", "rftn_ce": "Orchestra/RFTN20_CE",
    "sevo": "Primus/EXP_SEVO", "des": "Primus/EXP_DES",
}


def _piecewise(rng, n, start, end, base, seg=300, lo=0.6, hi=1.4):
    r = np.zeros(n)
    for s in range(int(start), int(end), seg):
        r[s: min(int(end), s + seg)] = base * rng.uniform(lo, hi)
    return r


def make_case(caseid: int, subjectid: int, rng, weight=70.0, age=55.0, sex="M", height=170.0, dur_min=100,
              sevo=False, short_drug=False, nibp_only=False, bolus_mgkg=1.0):
    anestart = 120.0
    aneend = anestart + dur_min * 60
    opstart = anestart + 25 * 60
    opend = aneend - 10 * 60
    n = int(aneend + 120)
    t = np.arange(n)
    p_end = anestart + (20 * 60 if short_drug else dur_min * 60)
    rate_p = _piecewise(rng, n, anestart, p_end, 6.0 * weight / 20.0)          # mL/h of 20 mg/mL
    rate_r = _piecewise(rng, n, anestart, aneend, 0.1 * weight * 60 / 20.0)    # mL/h of 20 ug/mL
    tb = int(anestart + 40 * 60)
    bolus_ml = bolus_mgkg * weight / 20.0
    if bolus_ml > 0:                       # Orchestra bolus: 1200 mL/h until the bolus volume is delivered
        dur = bolus_ml / 1200.0 * 3600.0
        k = int(np.floor(dur))
        rate_p[tb: tb + k] += 1200.0
        rate_p[tb + k] += 1200.0 * (dur - k)
    vol_p = np.cumsum(rate_p / 3600.0)
    vol_r = np.cumsum(rate_r / 3600.0)
    # PK at 1 s (exact ZOH with dt=1)
    cov = torch.tensor([[age, 1.0 if sex == "M" else 0.0, height, weight, 2.0]], dtype=torch.float64)
    Ad, Bd = pkpd.system(cov, dt=1.0, dtype=torch.float64)
    u = np.stack([np.diff(np.concatenate([[0.0], vol_p])) * 20.0, rate_r / 3600.0 * 20.0], -1)  # mg/s, ug/s
    A, Bm = Ad[0].numpy(), Bd[0].numpy()
    x = np.zeros((n, pkpd.N_STATES))
    xi = np.zeros(pkpd.N_STATES)
    for k in range(n):
        xi = A @ xi + Bm @ u[k]
        x[k] = xi
    cep, cer = x[:, pkpd.IDX_CE_P], x[:, pkpd.IDX_CE_R]
    stim = np.where((t >= opstart) & (t < opstart + 600), 8.0 * np.exp(-(t - opstart) / 300.0), 0.0)
    bis = pkpd.bis_bouillon(torch.tensor(cep), torch.tensor(cer)).numpy() + stim + rng.normal(0, 2, n)
    bis = np.clip(bis, 0, 100)
    sqi = np.full(n, 90.0)
    s0 = int(anestart + rng.integers(30, 60) * 60)
    sqi[s0: s0 + 300] = 40.0
    mapv = 85 - 8 * cep / 3 - 3 * cer / 3 + 1.2 * stim + rng.normal(0, 3, n)
    hr = 70 + rng.normal(0, 2, n)
    odd = (t % 2) == 1
    def orch(v):
        v = v.astype(float).copy()
        v[odd] = np.nan
        return v
    df = pd.DataFrame({
        T["bis"]: bis, T["sqi"]: sqi, T["ppf_rate"]: orch(rate_p), T["ppf_vol"]: orch(vol_p),
        T["rftn_rate"]: orch(rate_r), T["rftn_vol"]: orch(vol_r),
        T["art_mbp"]: np.full(n, np.nan) if nibp_only else mapv,
        T["nibp_mbp"]: orch(np.round(pd.Series(np.where(t % 300 == 0, mapv, np.nan)).ffill().to_numpy())),  # held, re-sent every 2 s
        T["hr"]: hr,
        T["ppf_cp"]: orch(x[:, 0] * 1.05), T["ppf_ce"]: orch(cep * 1.05),
        T["rftn_cp"]: orch(x[:, pkpd.N_PROP] * 0.95), T["rftn_ce"]: orch(cer * 0.95),
        T["sevo"]: np.where((t > anestart + 600) & (t < anestart + 900), 1.5, 0.0) if sevo else np.full(n, np.nan),
        T["des"]: np.full(n, np.nan),
    }).astype(np.float32)
    meta = {"caseid": caseid, "subjectid": subjectid, "ane_type": "General", "casestart": 0, "caseend": n,
            "anestart": anestart, "aneend": aneend, "opstart": opstart, "opend": opend, "age": age, "sex": sex,
            "height": height, "weight": weight, "asa": 2.0}
    return df, meta


def make_dataset(n_cases: int = 30, seed: int = 0, dur_min: int = 100):
    """Returns (cases table, track table, {caseid: raw DataFrame}) with a few cases to be filtered."""
    rng = np.random.default_rng(seed)
    raws, metas = {}, []
    for i in range(n_cases):
        cid = 1000 + i
        sid = 500 + i // 2 if i < 8 else 600 + i   # first 8 cases: pairs of cases per subject
        kw = dict(weight=float(rng.uniform(50, 95)), age=float(rng.uniform(25, 80)),
                  sex="M" if rng.random() < 0.5 else "F", height=float(rng.uniform(150, 190)), dur_min=dur_min)
        if i == n_cases - 1:
            kw["sevo"] = True
        if i == n_cases - 2:
            kw["short_drug"] = True
        if i == n_cases - 3:
            kw["nibp_only"] = True
        df, meta = make_case(cid, sid, rng, **kw)
        raws[cid] = df
        metas.append(meta)
    # metadata-only exclusions
    metas.append({**metas[0], "caseid": 2000, "subjectid": 900, "ane_type": "Spinal"})
    metas.append({**metas[0], "caseid": 2001, "subjectid": 901, "aneend": metas[0]["anestart"] + 30 * 60})
    cases = pd.DataFrame(metas)
    trks = []
    for cid, df in raws.items():
        for col in df.columns:
            if df[col].notna().any():
                trks.append({"tid": f"{cid}-{col}", "caseid": cid, "tname": col})
    for cid in (2000, 2001):
        for col in raws[1000].columns:
            trks.append({"tid": f"{cid}-{col}", "caseid": cid, "tname": col})
    return cases, pd.DataFrame(trks), raws
