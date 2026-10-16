import pandas as pd
import pytest
import torch

from awm import data as D
from awm import probes, utils
from awm.models import build_model


@pytest.fixture(scope="module")
def probe_states(synth_root):
    return D.load_probe_states("val").head(12)


def test_identical_arm_gives_zero_response(splits, probe_states, norm_stats):
    torch.manual_seed(0)
    m = build_model(utils.load_model_config("rssm", quick=True), norm_stats).eval()
    b = D.window_batch(splits["val"], probe_states, 60, 0)
    st = m.observe(b["obs"], b["mask"], b["act"], b["ctx"], b["phase"])
    base = probes.base_rates(b["act"])
    resp = probes.probe(m, st, base, {}, seed=3, n_samples=5, horizon=30)
    assert torch.count_nonzero(resp) == 0
    # a real arm differs
    resp_up = probes.probe(m, st, base, {"prop": {"mult": 1.5}}, seed=3, n_samples=5, horizon=30)
    assert torch.count_nonzero(resp_up) > 0


def test_reference_has_zero_sign_violations(splits, probe_states, norm_stats):
    ref = build_model(utils.load_model_config("pkpd"), norm_stats)
    r = probes.run_probes(ref, splits["val"], probe_states, n_samples=1, model_name="pkpd")
    s = probes.score(r, r)
    assert s.loc[0, "svr"] == 0.0
    assert s.loc[0, "tau_mean"] == pytest.approx(-1.0)
    assert s.loc[0, "ttp_err_median"] == 0.0


def test_arms_and_scoring_detect_wrong_signs(splits, probe_states, norm_stats):
    ref = build_model(utils.load_model_config("pkpd"), norm_stats)
    r = probes.run_probes(ref, splits["val"], probe_states, n_samples=1, model_name="pkpd")
    flipped = r.copy()
    flipped[["d_bis", "d_map"]] *= -1
    flipped["model"] = "anti_pharmacology"
    s = probes.score(pd.concat([r, flipped]), r).set_index("model")
    assert s.loc["anti_pharmacology", "svr_propofol"] > 0.5
    assert s.loc["anti_pharmacology", "tau_mean"] == pytest.approx(1.0)


def test_arm_actions():
    base = torch.tensor([[6.0, 0.1]])
    a = probes.arm_actions(base, {"prop": {"bolus_mgkg": 0.5}}, 3)
    assert a[0, 0, 0] == pytest.approx(6.0 + 180.0) and a[0, 1, 0] == pytest.approx(6.0)
    a = probes.arm_actions(base, {"remi": {"mult": 0.0}}, 2)
    assert (a[..., 1] == 0).all() and (a[..., 0] == 6.0).all()


def test_probe_config_frozen_fields():
    cfg = probes.load_arms()
    assert set(cfg["sign_arms"]) <= set(cfg["arms"])
    assert cfg["eval_step"] == 30 and cfg["horizon_steps"] == 90 and cfg["n_samples"] == 50
