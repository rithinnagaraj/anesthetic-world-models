"""A policy trained in one world model runs unchanged in every other model and on real data."""
import pytest
import torch

from awm import data as D
from awm import utils
from awm.models import build_model
from awm.policy import (history_buffer, imagine_rollout, load_policy_config, observe_batch, sample_start_points,
                        train_policy)
from awm.reward import load_reward_config


@pytest.fixture(scope="module")
def actor(splits, norm_stats):
    wm = build_model(utils.load_model_config("rssm", quick=True), norm_stats)
    cfg = load_policy_config(quick=True)
    cfg["updates"] = 20
    actor, metrics = train_policy(wm, seed=0, cfg=cfg, cases=splits["train"], device="cpu", log=lambda s: None)
    assert metrics["updates"] == 20
    return actor


@pytest.mark.parametrize("judge", ["gru", "transformer", "rssm", "rssm_ensemble", "hybrid", "pkpd"])
def test_runs_in_every_world_model(actor, judge, splits, norm_stats):
    m = build_model(utils.load_model_config(judge, quick=True), norm_stats).eval()
    pts = sample_start_points(splits["val"], 6, 60, 0)
    b = D.window_batch(splits["val"], pts, 60, 0)
    st = observe_batch(m, b)
    with torch.no_grad():
        ro = imagine_rollout(m, st, actor, history_buffer(b), H=12, generator=utils.make_generator(0),
                             reward_cfg=load_reward_config(), deterministic=True, collect_latent=False)
    assert ro["act"].shape == (6, 12, 2)
    assert (ro["act"] >= 0).all() and (ro["act"] <= 1).all()
    assert torch.isfinite(ro["reward"]).all()


def test_runs_on_real_data(actor, splits):
    pts = sample_start_points(splits["val"], 8, 60, 1)
    b = D.window_batch(splits["val"], pts, 60, 0)
    feats = D.obs_features(b["obs"], b["mask"], b["act"], b["ctx"]["cov_raw"], splits["val"].norm)
    assert feats.shape == (8, D.FEATURE_DIM)
    a = actor.act(feats)
    assert a.shape == (8, 2) and (a >= 0).all() and (a <= 1).all()


def test_obs_features_handle_missing():
    from awm.data import Normalizer

    stats = {"obs": {k: {"mean": 50.0, "sd": 10.0} for k in ("bis", "map", "hr")},
             "act_scale": {"prop_mgkgh": 10.0, "remi_ugkgmin": 0.2},
             "cov": {k: {"mean": 1.0, "sd": 1.0} for k in ("age", "height", "weight", "asa")}}
    norm = Normalizer(stats)
    obs = torch.full((1, 6, 3), 60.0)
    mask = torch.ones(1, 6, 3)
    mask[0, 3:, 0] = 0
    f = D.obs_features(obs, mask, torch.zeros(1, 6, 2), torch.ones(1, 5), norm)
    bis_feats = f[0, :18].view(6, 3)[:, 0]
    assert torch.allclose(bis_feats, torch.ones(6))   # last valid BIS carried forward
