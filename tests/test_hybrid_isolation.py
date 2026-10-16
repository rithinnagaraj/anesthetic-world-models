"""Protects the core claim of H2: with residual_sees_dose=False, future doses reach the hybrid's
predictions only through the PK/PD path."""
import pytest
import torch

from awm import data as D
from awm import utils
from awm.models import build_model


def _rollout(sees_dose: bool, window, norm_stats):
    cfg = utils.load_model_config("hybrid", quick=True)
    cfg["model"]["residual_sees_dose"] = sees_dose
    torch.manual_seed(0)
    m = build_model(cfg, norm_stats).eval()
    st = m.observe(window["obs"], window["mask"], window["act"], window["ctx"], window["phase"])
    fut = window["f_act"].clone().requires_grad_(True)
    g = utils.make_generator(0)
    r = m.rollout_init(st, 2, g)
    res, preds = [], []
    phases = D.extrapolate_phase(st["last_phase"], fut.shape[1])
    for h in range(fut.shape[1]):
        o, r = m.rollout_step(r, fut[:, h].repeat(2, 1), g, phases[:, h].repeat(2, 1))
        res.append(r["residual"])
        preds.append(o)
    return fut, torch.stack(res).sum(), torch.stack(preds)[..., 0].sum()


@pytest.fixture(scope="module")
def window(splits):
    return D.window_batch(splits["val"], D.load_anchors("val").head(3), 60, 20)


def test_residual_gradient_wrt_future_actions_is_zero(window, norm_stats):
    fut, residual, _ = _rollout(False, window, norm_stats)
    (grad,) = torch.autograd.grad(residual, fut, allow_unused=True)
    assert grad is None or torch.count_nonzero(grad) == 0


def test_doses_still_act_through_pk(window, norm_stats):
    fut, _, bis = _rollout(False, window, norm_stats)
    (grad,) = torch.autograd.grad(bis, fut)
    assert grad[..., 0].abs().sum() > 0  # propofol moves BIS through PK/PD


def test_control_residual_sees_dose_has_gradient(window, norm_stats):
    fut, residual, _ = _rollout(True, window, norm_stats)
    (grad,) = torch.autograd.grad(residual, fut, allow_unused=True)
    assert grad is not None and grad.abs().sum() > 0
