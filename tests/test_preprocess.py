import numpy as np
import pandas as pd
import pytest

from conftest import data_config_for_tests, load_preprocess
from synthetic import make_case

pre = load_preprocess()


@pytest.fixture(scope="module")
def cfg(synth_root):
    return data_config_for_tests(synth_root)


def _row(meta):
    return pd.Series(meta)


def test_unit_conversions_constant_infusion(cfg):
    rng = np.random.default_rng(1)
    df, meta = make_case(1, 1, rng, weight=80.0, bolus_mgkg=0.0)
    n = len(df)
    # constant infusions: propofol 24 mL/h (20 mg/mL), remifentanil 12 mL/h (20 ug/mL)
    t = np.arange(n)
    on = (t >= meta["anestart"]) & (t < meta["aneend"])
    rp, rr = np.where(on, 24.0, 0.0), np.where(on, 12.0, 0.0)
    df["Orchestra/PPF20_RATE"], df["Orchestra/RFTN20_RATE"] = rp, rr
    df["Orchestra/PPF20_VOL"], df["Orchestra/RFTN20_VOL"] = np.cumsum(rp / 3600), np.cumsum(rr / 3600)
    res = pre.process_case(df, _row(meta), cfg)
    ts = res["timeseries"]
    mid = ts.iloc[10:-10]
    # 24 mL/h * 20 mg/mL / 80 kg = 6 mg/kg/h ; 12 mL/h * 20 ug/mL / 80 kg / 60 = 0.05 ug/kg/min
    np.testing.assert_allclose(mid["prop_mgkgh"], 6.0, rtol=1e-4)
    np.testing.assert_allclose(mid["remi_ugkgmin"], 0.05, rtol=1e-4)


def test_volume_track_captures_bolus(cfg):
    rng = np.random.default_rng(2)
    df, meta = make_case(1, 1, rng, weight=70.0, bolus_mgkg=1.0)
    ts = pre.process_case(df, _row(meta), cfg)["timeseries"]
    tb = int(meta["anestart"] + 40 * 60)
    step = (tb - int(np.ceil(meta["anestart"]))) // 10
    infusion = np.median(ts["prop_mgkgh"].iloc[step - 20: step - 2])
    # 1 mg/kg in one 10 s bin = 360 mg/kg/h on top of the infusion (spread over at most 3 bins)
    extra = ts["prop_mgkgh"].iloc[step: step + 3].sum() - 3 * infusion
    assert extra == pytest.approx(360.0, rel=0.03)


def test_volume_counter_jump_falls_back_to_rate(cfg):
    rng = np.random.default_rng(4)
    df, meta = make_case(1, 1, rng, weight=70.0, bolus_mgkg=0.0)
    clean = pre.process_case(df.copy(), _row(meta), cfg)
    j = int(meta["anestart"] + 50 * 60) + 3
    df.loc[j:, "Orchestra/PPF20_VOL"] += 47.37         # counter artifact seen in VitalDB
    res = pre.process_case(df, _row(meta), cfg)
    assert res["info"]["prop_vol_jumps"] == 1
    a, b = clean["timeseries"]["prop_mgkgh"].to_numpy(), res["timeseries"]["prop_mgkgh"].to_numpy()
    assert np.max(np.abs(a - b)) < 0.5                 # rate-based fallback, no 47 mL spike
    assert res["info"]["prop_vol_rate_disagreement"] < 0.05


def test_binning_and_masks(cfg):
    rng = np.random.default_rng(3)
    df, meta = make_case(1, 1, rng)
    sqi = df["BIS/SQI"].to_numpy()
    low = np.flatnonzero(sqi < 50)
    res = pre.process_case(df, _row(meta), cfg)
    ts = res["timeseries"]
    s0 = int(np.ceil(meta["anestart"]))
    fully_low = [(i - s0) // 10 for i in low if (i - s0) % 10 == 0 and np.all(sqi[i:i + 10] < 50)]
    assert len(fully_low) > 0
    assert (ts.loc[ts["step"].isin(fully_low), "m_bis"] == 0).all()
    assert ts.loc[ts["step"].isin(fully_low), "bis"].isna().all()   # no interpolated values stored
    # median of valid samples
    k = 50
    raw = df["BIS/BIS"].to_numpy()[s0 + 10 * k: s0 + 10 * k + 10]
    assert ts.loc[k, "bis"] == pytest.approx(np.median(raw), rel=1e-5)
    # phase features
    assert ts["post_incision"].iloc[0] == 0 and ts["post_incision"].iloc[-1] == 1
    assert ts["maintenance"].iloc[0] == 0


def test_held_nibp_counts_only_new_readings(cfg):
    rng = np.random.default_rng(5)
    df, meta = make_case(1, 1, rng, nibp_only=True)
    res = pre.process_case(df, _row(meta), cfg)
    assert res["info"]["map_source"] == "nibp"
    ts = res["timeseries"]
    # one cuff reading every 300 s -> ~1 observed bin in 30, not every bin
    n_cuff = len(ts) * 10 / 300
    assert abs(ts["m_map"].sum() - n_cuff) <= 2
    assert pre._new_readings(np.array([np.nan, 80, np.nan, 80, 80, 75, np.nan, 75, 90.0])).tolist() == \
        [False, True, False, False, False, True, False, False, True]


def test_no_subject_in_two_splits(synth_root):
    from awm import data

    c = data.load_cohort()
    assert c.groupby("subjectid")["split"].nunique().max() == 1
    assert set(c["split"]) <= {"train", "val", "test"}


def test_norm_stats_training_only(synth_root, cfg):
    from awm import data

    c = data.load_cohort()
    ts = data.load_timeseries()
    full = pre.compute_norm_stats(c, ts, cfg)
    tr = c[c["split"] == "train"]
    only_train = pre.compute_norm_stats(tr, ts[ts["caseid"].isin(tr["caseid"])], cfg)
    assert full == only_train
    assert full == data.load_norm_stats()


def test_flow_monotone_and_filters(synth_root):
    flow = pd.read_csv(synth_root / "data" / "processed" / "cohort_flow.csv")
    assert (flow["n_cases"].diff().fillna(0) <= 0).all()
    exc = pd.read_csv(synth_root / "data" / "processed" / "excluded_cases.csv")
    assert set(exc["reason"]) == {"volatile_agent", "drug_infusion_too_short"}
    from awm import data

    c = data.load_cohort()
    assert (c["map_source"] == "nibp").sum() == 1


def test_deterministic_reruns(synth_raw, synth_root, tmp_path, cfg):
    cases, trks, raws = synth_raw
    a = pre.run_pipeline(cases, trks, lambda cid: raws.get(cid), cfg, tmp_path / "a")
    b = pre.run_pipeline(cases, trks, lambda cid: raws.get(cid), cfg, tmp_path / "b")
    assert a["manifest"]["checksums"] == b["manifest"]["checksums"]
    assert (tmp_path / "a" / "manifest.json").read_bytes() == (tmp_path / "b" / "manifest.json").read_bytes()


def test_eval_sets(synth_root):
    from awm import data

    p = pd.read_parquet(synth_root / "data" / "processed" / "probe_states.parquet")
    ts = data.load_timeseries().set_index(["caseid", "step"])
    rows = ts.loc[list(zip(p["caseid"], p["step"]))]
    assert rows["bis"].between(40, 60).all() and (rows["m_map"] == 1).all() and (rows["maintenance"] == 1).all()
    assert set(p["stratum"]) <= {"pre_incision", "peri_incision", "post_incision"}
    assert (p["step"] >= 59).all()


def test_test_split_locked(synth_root):
    from awm import data

    with pytest.raises(PermissionError):
        data.load_split("test")
    assert len(data.load_split("test", final=True, with_pk=False)) >= 1
