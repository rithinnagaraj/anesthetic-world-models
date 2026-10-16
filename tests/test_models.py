import pytest
import torch
from torch.utils.data import DataLoader

from awm import data as D
from awm import utils
from awm.models import build_model

MODELS = ["gru", "transformer", "rssm", "rssm_ensemble", "hybrid", "pkpd"]
TRAINABLE = [m for m in MODELS if m != "pkpd"]


@pytest.fixture(scope="module")
def window(splits):
    va = splits["val"]
    anchors = D.load_anchors("val").head(4)
    return D.window_batch(va, anchors, 60, 30)


@pytest.mark.parametrize("name", MODELS)
def test_shapes_and_common_random_numbers(name, window, norm_stats):
    torch.manual_seed(0)
    m = build_model(utils.load_model_config(name, quick=True), norm_stats).eval()
    st = m.observe(window["obs"], window["mask"], window["act"], window["ctx"], window["phase"])
    y1 = m.imagine(st, window["f_act"], n_samples=3, seed=7)
    y2 = m.imagine(st, window["f_act"], n_samples=3, seed=7)
    assert y1.shape == (3, 4, 30, 3)
    assert torch.isfinite(y1).all()
    assert torch.equal(y1, y2)
    if name != "pkpd":
        y3 = m.imagine(st, window["f_act"], n_samples=3, seed=8)
        assert not torch.equal(y1, y3)


@pytest.mark.parametrize("name", TRAINABLE)
def test_loss_components(name, splits, norm_stats):
    m = build_model(utils.load_model_config(name, quick=True), norm_stats)
    b = next(iter(DataLoader(D.SequenceDataset(splits["train"], 48, 24), batch_size=4)))
    out = m.loss(b)
    assert "total" in out and torch.isfinite(out["total"])
    out["total"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


@pytest.mark.slow
@pytest.mark.parametrize("name", TRAINABLE)
def test_overfits_five_cases(name, splits, norm_stats):
    utils.seed_everything(0)
    five = splits["train"].subset([c.caseid for c in splits["train"].cases[:5]])
    ds = D.SequenceDataset(five, 48, 24)
    fixed = next(iter(DataLoader(ds, batch_size=len(ds))))
    m = build_model(utils.load_model_config(name, quick=True), norm_stats)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)

    def nll():
        m.eval()
        with torch.no_grad():
            torch.manual_seed(1)
            return float(m.loss(fixed)["nll"])

    before = nll()
    loader = DataLoader(ds, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(0))
    steps = 0
    while steps < 80:
        for b in loader:
            m.train()
            loss = m.loss(b)["total"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 100)
            opt.step()
            steps += 1
            if steps >= 80:
                break
    after = nll()
    assert after < before - 0.5, f"{name}: NLL {before:.3f} -> {after:.3f}"


def test_ensemble_reports_uncertainty(window, norm_stats):
    m = build_model(utils.load_model_config("rssm_ensemble", quick=True), norm_stats).eval()
    st = m.observe(window["obs"], window["mask"], window["act"], window["ctx"], window["phase"])
    y, info = m.imagine(st, window["f_act"], n_samples=2, seed=0, return_info=True)
    assert info["unc"].shape == (2, 4, 30) and (info["unc"] >= 0).all()


def test_registry_roundtrip(synth_root, norm_stats):
    from awm import registry

    cfg = utils.load_model_config("rssm", quick=True)
    cfg = utils.deep_merge(cfg, {"train": {"max_steps": 2, "eval_every": 2}})
    cfg["name"] = "rssm_roundtrip_quick"
    m = registry.get_or_train(cfg, 0, allow_train=True, device="cpu", log=lambda s: None)
    m2 = registry.load("rssm_roundtrip_quick", 0, cfg_hash=m.registry_info["config_hash"])
    for (k, a), (_, b) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), k
    assert "rssm_roundtrip_quick" in set(registry.list()["name"])
    with pytest.raises(registry.MissingCheckpoint, match="scripts/train_world_model.py"):
        registry.get_or_train(utils.load_model_config("rssm"), 3, allow_train=False)


@pytest.mark.gpu
def test_bf16_training_step_on_gpu(splits, norm_stats):
    m = build_model(utils.load_model_config("hybrid", quick=True), norm_stats).cuda()
    b = next(iter(DataLoader(D.SequenceDataset(splits["train"], 48, 24), batch_size=4)))
    b = {k: v.cuda() for k, v in b.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m.loss(b)
    out["total"].backward()
    assert torch.isfinite(out["total"])
