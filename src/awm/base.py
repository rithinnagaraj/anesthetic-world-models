"""Abstract world-model interface shared by every model (re-exported by :mod:`awm.models`).

All models use physical units at the interface (see :mod:`awm.data`). Besides the plan's
``observe`` / ``imagine`` / ``loss`` calls, every model implements a step API so policies can act
inside imagination:

* ``rollout_init(state, n_samples, generator) -> rstate`` expands a filtered state to
  ``N = n_samples * B`` trajectories (sample-major: index ``s * B + b``),
* ``rollout_step(rstate, act, generator, phase) -> (obs, rstate)`` advances one 10 s step,
* ``latent(rstate) -> Tensor[N, d]`` exposes features for the critic.

Every random draw goes through the explicit ``torch.Generator`` with shapes that do not depend on
the actions, so two rollouts with the same seed share noise (common random numbers, E2).
"""
from __future__ import annotations

import torch
from torch import nn

from .data import Normalizer, extrapolate_phase, phase_features
from .utils import make_generator


class WorldModel(nn.Module):
    family = "base"
    trainable = True

    def __init__(self, cfg: dict, norm_stats: dict):
        super().__init__()
        self.cfg = cfg
        self.norm_stats = norm_stats
        self.norm = Normalizer(norm_stats)
        self.mcfg = cfg.get("model", {})
        self.register_buffer("_device_probe", torch.zeros(1), persistent=False)

    # ------------------------------------------------------------------ helpers
    @property
    def device(self) -> torch.device:
        return self._device_probe.device

    @property
    def uses_phase(self) -> bool:
        return bool(self.mcfg.get("use_phase", False))

    def phase_in(self, phase: torch.Tensor | None) -> torch.Tensor | None:
        if not self.uses_phase or phase is None:
            return None
        return phase_features(phase)

    def scaled_act(self, act: torch.Tensor) -> torch.Tensor:
        return self.norm.act(act).clamp(0.0, float(self.mcfg.get("max_scaled_action", 20.0)))

    # ------------------------------------------------------------------ interface
    def observe(self, obs, mask, act, ctx, phase=None) -> dict:
        raise NotImplementedError

    def rollout_init(self, state: dict, n_samples: int, generator: torch.Generator) -> dict:
        raise NotImplementedError

    def rollout_step(self, rstate: dict, act: torch.Tensor, generator: torch.Generator,
                     phase: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        raise NotImplementedError

    def latent(self, rstate: dict) -> torch.Tensor:
        raise NotImplementedError

    def loss(self, batch: dict) -> dict:
        raise NotImplementedError

    def imagine(self, state: dict, future_act: torch.Tensor, n_samples: int = 1, seed: int = 0,
                future_phase: torch.Tensor | None = None, return_info: bool = False):
        """Roll forward under a fixed future action sequence.

        ``future_act``: [B, H, 2] physical units. Returns observation samples [n_samples, B, H, 3]
        (and, with ``return_info``, a dict of per-step extras such as the ensemble SD).
        """
        B, H, _ = future_act.shape
        if self.training:  # dropout would draw from the global RNG and break common random numbers
            self.eval()
            try:
                return self.imagine(state, future_act, n_samples, seed, future_phase, return_info)
            finally:
                self.train()
        g = make_generator(seed, future_act.device)
        r = self.rollout_init(state, n_samples, g)
        if future_phase is None and "last_phase" in state:
            future_phase = extrapolate_phase(state["last_phase"], H)
        outs, uncs = [], []
        for h in range(H):
            a = future_act[:, h].repeat(n_samples, 1)
            ph = future_phase[:, h].repeat(n_samples, 1) if future_phase is not None else None
            o, r = self.rollout_step(r, a, g, ph)
            outs.append(o)
            if "unc" in r:
                uncs.append(r["unc"])
        y = torch.stack(outs, 1).view(n_samples, B, H, 3)
        if not return_info:
            return y
        info = {}
        if uncs:
            info["unc"] = torch.stack(uncs, 1).view(n_samples, B, H)
        return y, info


def expand(t: torch.Tensor, n: int) -> torch.Tensor:
    """[B, ...] -> [n*B, ...] sample-major."""
    return t.repeat(n, *([1] * (t.dim() - 1)))


def last_valid(obs: torch.Tensor, mask: torch.Tensor, default: torch.Tensor) -> torch.Tensor:
    """Last observed value per signal within a history window ([B,T,3] -> [B,3])."""
    T = obs.shape[1]
    idx = torch.arange(T, device=obs.device).view(1, T, 1).expand_as(mask)
    pos = torch.where(mask > 0, idx, torch.full_like(idx, -1)).max(dim=1).values  # [B,3]
    gathered = obs.gather(1, pos.clamp(min=0).unsqueeze(1)).squeeze(1)
    return torch.where(pos >= 0, gathered, default.expand_as(gathered))
