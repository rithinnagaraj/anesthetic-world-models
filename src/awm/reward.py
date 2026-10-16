"""Reward (research plan: "MDP definition"), identical for imagination, real data and E6.

    r = -max(0, |BIS-50| - 10)/10 - max(0, 65 - MAP)/10 - lambda_p u_p - lambda_r u_r - lambda_delta ||a - a_prev||_1

``obs`` is physical [..., 3] (BIS, MAP, HR); ``act`` / ``prev_act`` are scaled [0, 1] rates [..., 2].
"""
from __future__ import annotations

import torch

from . import utils


def load_reward_config(path=None) -> dict:
    return utils.load_yaml(path or utils.configs_dir() / "reward.yaml")


def components(obs: torch.Tensor, act: torch.Tensor, prev_act: torch.Tensor, cfg: dict) -> dict:
    bis, mapv = obs[..., 0], obs[..., 1]
    return {
        "bis": torch.clamp((bis - cfg["bis_target"]).abs() - cfg["bis_halfwidth"], min=0.0) / cfg["bis_scale"],
        "map": torch.clamp(cfg["map_min"] - mapv, min=0.0) / cfg["map_scale"],
        "prop": act[..., 0],
        "remi": act[..., 1],
        "delta": (act - prev_act).abs().sum(-1),
    }


def reward(obs: torch.Tensor, act: torch.Tensor, prev_act: torch.Tensor, cfg: dict) -> torch.Tensor:
    c = components(obs, act, prev_act, cfg)
    return -(c["bis"] + c["map"] + cfg["lambda_p"] * c["prop"] + cfg["lambda_r"] * c["remi"]
             + cfg["lambda_delta"] * c["delta"])


def calibrate_dose_weights(obs: torch.Tensor, act: torch.Tensor, cfg: dict) -> dict:
    """Choose lambda_p, lambda_r so the dose terms are ``dose_fraction`` of the typical total penalty
    on (validation) data, split equally between the drugs: D = f/(1-f) * S, lambda_d = D / (2 E[u_d]).

    ``obs`` [N,3] physical (valid rows only), ``act`` [N,2] scaled.
    """
    c = components(obs, act, act, cfg)
    state_pen = (c["bis"] + c["map"]).mean().item()
    f = cfg["dose_fraction"]
    dose_total = f / (1 - f) * state_pen
    out = dict(cfg)
    out["lambda_p"] = round(dose_total / 2 / max(c["prop"].mean().item(), 1e-6), 6)
    out["lambda_r"] = round(dose_total / 2 / max(c["remi"].mean().item(), 1e-6), 6)
    out["calibrated"] = True
    out["calibration_state_penalty"] = round(state_pen, 6)
    return out
