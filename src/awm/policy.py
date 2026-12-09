"""Actor-critic in imagination (E4).

The actor reads only :func:`awm.data.obs_features` (model-agnostic), so a policy trained in one
world model runs unchanged in every other model, the PK/PD reference and on real data. The critic
reads the training model's latent plus the same features and is used only during training.
Actor gradients flow through the frozen world model (dynamics backpropagation of lambda-returns),
with an entropy bonus.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch import nn

from . import data as D
from . import utils
from .reward import reward as reward_fn_default

LOG2 = math.log(2.0)


# ============================================================================ networks

def _mlp(inp, hidden, out, layers):
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        d = hidden
    mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


class Actor(nn.Module):
    """Tanh-squashed Gaussian over the scaled rates: a = (tanh(x) + 1) / 2 in [0, 1]^2."""

    def __init__(self, cfg: dict, norm_stats: dict):
        super().__init__()
        self.cfg = cfg
        self.norm_stats = norm_stats
        self.norm = D.Normalizer(norm_stats)
        a = cfg["policy"]["actor"]
        self.min_std, self.max_std = a["min_std"], a["max_std"]
        self.net = _mlp(D.FEATURE_DIM, a["hidden"], 4, a["layers"])

    def dist(self, feats):
        mean, s = self.net(feats).chunk(2, -1)
        std = self.min_std + (self.max_std - self.min_std) * torch.sigmoid(s)
        return mean, std

    def forward(self, feats, generator=None, deterministic=False):
        """Returns scaled action [N,2], log-prob [N] and a per-sample entropy estimate [N]."""
        mean, std = self.dist(feats)
        if deterministic:
            x = mean
        else:
            eps = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
            x = mean + std * eps
        a = (torch.tanh(x) + 1) / 2
        logp = (-0.5 * ((x - mean) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(-1)
        # change of variables for a = (tanh(x)+1)/2: da/dx = (1 - tanh^2)/2
        logp = logp - (torch.log(1 - torch.tanh(x) ** 2 + 1e-6) - LOG2).sum(-1)
        return a, logp, -logp

    @torch.no_grad()
    def act(self, feats: torch.Tensor, deterministic: bool = True, generator=None) -> torch.Tensor:
        return self.forward(feats, generator, deterministic)[0]


class Critic(nn.Module):
    def __init__(self, latent_dim: int, cfg: dict):
        super().__init__()
        c = cfg["critic"]
        self.net = _mlp(latent_dim + D.FEATURE_DIM, c["hidden"], 1, c["layers"])

    def forward(self, latent, feats):
        return self.net(torch.cat([latent, feats], -1)).squeeze(-1)


def build_actor(cfg: dict, norm_stats: dict) -> Actor:
    return Actor(cfg, norm_stats)


def load_policy_config(quick: bool = False) -> dict:
    cfg = utils.load_yaml(utils.configs_dir() / "policy.yaml")
    if quick:
        cfg = utils.deep_merge(cfg, cfg.get("quick", {}))
    return cfg


def policy_run_config(world_model, wm_seed: int, pcfg: dict, rcfg: dict, mopo_beta: float = 0.0,
                      quick: bool = False) -> dict:
    """Registry config for a policy trained in a loaded (frozen) ``world_model``."""
    info = getattr(world_model, "registry_info", {}) or {}
    return _policy_cfg(info.get("name", world_model.cfg["name"]), world_model.family, info.get("config_hash"),
                       wm_seed, pcfg, rcfg, mopo_beta, quick)


def policy_run_config_from_cfg(wcfg: dict, wm_seed: int, pcfg: dict, rcfg: dict, mopo_beta: float = 0.0,
                               quick: bool = False, data_version: str | None = None) -> dict:
    """Same as :func:`policy_run_config` from a world-model config, without loading it."""
    from . import registry

    h = "reference" if wcfg["family"] == "pkpd" else utils.config_hash(registry.keyed_config(wcfg, data_version))
    return _policy_cfg(wcfg["name"], wcfg["family"], h, wm_seed, pcfg, rcfg, mopo_beta, quick)


def _policy_cfg(wm_name, wm_family, wm_hash, wm_seed, pcfg, rcfg, mopo_beta, quick) -> dict:
    name = f"policy_{wm_name}" + (f"_mopo{mopo_beta:g}" if mopo_beta else "")
    pc = {k: v for k, v in pcfg.items() if k not in ("quick", "baselines", "evaluation")}
    return {"name": name, "family": "policy", "world_model": wm_name.replace("_quick", ""),
            "world_model_name": wm_name, "world_model_family": wm_family, "world_model_hash": wm_hash,
            "world_model_seed": wm_seed, "mopo_beta": float(mopo_beta), "policy": pc, "reward": rcfg,
            "is_quick": bool(quick)}


# ============================================================================ state utilities

def index_state(state, idx):
    """Select batch rows from a (nested) model state."""
    if isinstance(state, torch.Tensor):
        return state[idx]
    if isinstance(state, dict):
        return {k: index_state(v, idx) for k, v in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(index_state(v, idx) for v in state)
    return state


def cat_states(states: list):
    s0 = states[0]
    if isinstance(s0, torch.Tensor):
        return torch.cat(states, 0)
    if isinstance(s0, dict):
        return {k: cat_states([s[k] for s in states]) for k in s0}
    if isinstance(s0, (list, tuple)):
        return type(s0)(cat_states([s[i] for s in states]) for i in range(len(s0)))
    return s0


@torch.no_grad()
def observe_batch(world_model, batch: dict, chunk: int = 256) -> dict:
    """Filter a window batch (from data.window_batch) into the model's state, in chunks."""
    B = batch["obs"].shape[0]
    parts = []
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        ctx = {k: v[sl] for k, v in batch["ctx"].items()}
        parts.append(world_model.observe(batch["obs"][sl], batch["mask"][sl], batch["act"][sl], ctx,
                                         batch["phase"][sl]))
    return cat_states(parts)


def history_buffer(batch: dict) -> dict:
    k = D.FEATURE_STEPS
    return {"obs": batch["obs"][:, -k:], "mask": batch["mask"][:, -k:], "act": batch["act"][:, -k:],
            "cov_raw": batch["ctx"]["cov_raw"], "last_phase": batch["phase"][:, -1]}


def expand_buffer(buf: dict, n: int) -> dict:
    return {k: v.repeat(n, *([1] * (v.dim() - 1))) for k, v in buf.items()}


def push(buf: dict, obs: torch.Tensor, act: torch.Tensor, obs_mask: torch.Tensor | None = None) -> dict:
    """Append one step. ``obs_mask`` [3] or [N,3] marks which signals count as observed (default: all)."""
    m = torch.ones_like(obs) if obs_mask is None else obs_mask.to(obs).expand_as(obs)
    return {**buf, "obs": torch.cat([buf["obs"][:, 1:], obs.unsqueeze(1)], 1),
            "mask": torch.cat([buf["mask"][:, 1:], m.unsqueeze(1)], 1),
            "act": torch.cat([buf["act"][:, 1:], act.unsqueeze(1)], 1)}


def imagined_obs_mask(world_model) -> torch.Tensor | None:
    """Signals a policy may read from imagined observations. The semi-synthetic data never record HR
    (norm stats carry ``hr_note``), so for models trained on them the imagined HR is masked as missing,
    exactly as it is in the data and in the true simulator (E6 phase 2). Real-data models: all observed."""
    if (getattr(world_model, "norm_stats", None) or {}).get("hr_note"):
        return torch.tensor([1.0, 1.0, 0.0])
    return None


def features(buf: dict, norm: D.Normalizer) -> torch.Tensor:
    return D.obs_features(buf["obs"], buf["mask"], buf["act"], buf["cov_raw"], norm)


# ============================================================================ rollouts

def imagine_rollout(world_model, start_states: dict, actor, buf: dict, H: int = 60, generator=None,
                    reward_cfg: dict | None = None, mopo_beta: float = 0.0, mopo_unit: float = 10.0,
                    deterministic: bool = False, n_samples: int = 1, collect_latent: bool = True,
                    reward_fn=reward_fn_default) -> dict:
    """Closed-loop rollout: at each step build obs_features, act, step the model, score the reward.

    ``actor`` is anything with ``forward(feats, generator, deterministic) -> (a, logp, ent)`` or
    ``act(feats)``. Returns per-step tensors stacked on dim 1 ([N, H, ...]).
    """
    norm = D.Normalizer(world_model.norm_stats)
    r = world_model.rollout_init(start_states, n_samples, generator)
    buf = expand_buffer(buf, n_samples) if n_samples > 1 else buf
    phases = D.extrapolate_phase(buf["last_phase"], H)
    prev_scaled = norm.act(buf["act"][:, -1]).clamp(0, 1)
    obs_mask = imagined_obs_mask(world_model)
    out = {k: [] for k in ("feats", "latent", "reward", "logp", "ent", "act", "obs", "unc")}
    for h in range(H):
        f = features(buf, norm)
        if isinstance(actor, Actor):
            a, logp, ent = actor(f, generator, deterministic)
        else:
            a = actor.act(f)
            logp = ent = torch.zeros(a.shape[0], device=a.device)
        if collect_latent:
            out["latent"].append(world_model.latent(r))
        a_phys = norm.act_inv(a)
        o, r = world_model.rollout_step(r, a_phys, generator, phases[:, h])
        rew = reward_fn(o, a, prev_scaled, reward_cfg)
        if "unc" in r:
            out["unc"].append(r["unc"])
            if mopo_beta:
                rew = rew - mopo_beta * r["unc"] / mopo_unit
        buf = push(buf, o, a_phys, obs_mask)
        prev_scaled = a
        for k, v in (("feats", f), ("reward", rew), ("logp", logp), ("ent", ent), ("act", a), ("obs", o)):
            out[k].append(v)
    out["final_feats"] = features(buf, norm)
    if collect_latent:
        out["final_latent"] = world_model.latent(r)
    return {k: (torch.stack(v, 1) if isinstance(v, list) and v else v) for k, v in out.items()}


def lambda_returns(rewards, values, bootstrap, gamma, lam):
    """rewards [N,H] (r_{t+1}), values [N,H] (V(s_{t+1}) for t<H-1 ...), bootstrap [N] = V(s_H).

    ``values[:, t]`` is the value of the state reached after step t. Returns R_t for t = 0..H-1.
    """
    H = rewards.shape[1]
    out = []
    nxt = bootstrap
    for t in reversed(range(H)):
        v_next = values[:, t]
        nxt = rewards[:, t] + gamma * ((1 - lam) * v_next + lam * nxt)
        out.append(nxt)
    return torch.stack(out[::-1], 1)


# ============================================================================ training

def sample_start_points(cases: D.CaseSet, n: int, history: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    cand = []
    for c in cases:
        idx = np.flatnonzero(c.phase[:, 3] > 0.5)
        idx = idx[idx >= history - 1]
        cand += [(c.caseid, int(i)) for i in idx]
    if not cand:
        raise RuntimeError("No maintenance start states available")
    sel = rng.choice(len(cand), size=min(n, len(cand)), replace=len(cand) < n)
    return [cand[i] for i in sorted(sel)]


def train_policy(world_model, reward_fn=reward_fn_default, seed: int = 0, cfg: dict | None = None,
                 reward_cfg: dict | None = None, data_version: str | None = None, device=None,
                 mopo_beta: float | None = None, cases: D.CaseSet | None = None, log=print):
    """Train an actor-critic inside a frozen world model. Returns (actor, metrics)."""
    from .reward import load_reward_config

    cfg = cfg or load_policy_config()
    reward_cfg = reward_cfg or load_reward_config()
    mopo_beta = cfg.get("mopo_beta", 0.0) if mopo_beta is None else mopo_beta
    device = utils.get_device(device)
    utils.seed_everything(seed)
    world_model = world_model.to(device).eval()
    world_model.requires_grad_(False)
    cases = cases or D.load_split("train", data_version=data_version)
    norm_stats = world_model.norm_stats

    # Start-state pool: posterior states from training maintenance segments.
    pts = sample_start_points(cases, cfg["start_pool"], cfg["history_steps"], seed)
    batch = D.window_batch(cases, pts, cfg["history_steps"], 0, device=device)
    pool = observe_batch(world_model, batch)
    pool_buf = history_buffer(batch)
    N = len(pts)

    run_cfg = {"policy": {k: v for k, v in cfg.items() if k not in ("quick", "baselines", "evaluation")}}
    actor = Actor(run_cfg, norm_stats).to(device)
    g = utils.make_generator(seed, device)
    with torch.no_grad():
        probe = imagine_rollout(world_model, index_state(pool, slice(0, 2)), actor,
                                index_state(pool_buf, slice(0, 2)), H=1, generator=g, reward_cfg=reward_cfg)
    latent_dim = probe["latent"].shape[-1]
    critic = Critic(latent_dim, cfg).to(device)
    target = copy.deepcopy(critic).requires_grad_(False)
    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg["actor"]["lr"])
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg["critic"]["lr"])
    rng = np.random.default_rng(seed + 1)
    hist, t0 = [], time.time()
    gamma, lam, H = cfg["gamma"], cfg["lam"], cfg["horizon"]
    # Fixed evaluation: the same start states and noise every time, deterministic actions, so the
    # learning curve is comparable across logs (the training batches are random and noisy).
    eval_idx = torch.arange(min(256, N), device=device)

    def evaluate() -> dict:
        with torch.no_grad():
            ev = imagine_rollout(world_model, index_state(pool, eval_idx), actor, index_state(pool_buf, eval_idx), H=H,
                                 generator=utils.make_generator(seed + 12345, device), reward_cfg=reward_cfg,
                                 mopo_beta=mopo_beta, mopo_unit=cfg["mopo_bis_unit"], deterministic=True,
                                 collect_latent=False, reward_fn=reward_fn)
        return {"eval_return": float(ev["reward"].sum(1).mean()), "eval_mean_prop": float(ev["act"][..., 0].mean()),
                "eval_mean_remi": float(ev["act"][..., 1].mean()), "eval_mean_bis": float(ev["obs"][..., 0].mean())}

    rec0 = {"update": 0, **evaluate(), "elapsed_s": 0.0}
    hist.append(rec0)
    log(f"[policy] {rec0}")
    # Keep the actor with the best fixed evaluation (judged only inside its own world model): learning
    # levels off within ~1k updates and later updates can drift slightly worse.
    best = {"update": 0, "eval_return": rec0["eval_return"], "state": copy.deepcopy(actor.state_dict())}
    for it in range(1, cfg["updates"] + 1):
        idx = torch.as_tensor(rng.choice(N, size=min(cfg["batch_size"], N), replace=False), device=device)
        ro = imagine_rollout(world_model, index_state(pool, idx), actor, index_state(pool_buf, idx), H=H,
                             generator=g, reward_cfg=reward_cfg, mopo_beta=mopo_beta,
                             mopo_unit=cfg["mopo_bis_unit"], reward_fn=reward_fn)
        lat = torch.cat([ro["latent"][:, 1:], ro["final_latent"].unsqueeze(1)], 1)  # state after each step
        fts = torch.cat([ro["feats"][:, 1:], ro["final_feats"].unsqueeze(1)], 1)
        v_next_t = target(lat.detach(), fts)            # gradient flows to the actor through features
        R = lambda_returns(ro["reward"], v_next_t, v_next_t[:, -1], gamma, lam)
        actor_loss = -(R.mean()) - cfg["actor"]["entropy"] * ro["ent"].mean()
        opt_a.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), cfg["grad_clip"])
        opt_a.step()

        # V(s_t) regresses onto R_t, the lambda-return from the state before step t.
        v = critic(ro["latent"].detach(), ro["feats"].detach())
        critic_loss = 0.5 * ((v - R.detach()) ** 2).mean()
        opt_c.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), cfg["grad_clip"])
        opt_c.step()
        with torch.no_grad():
            tau = cfg["critic"]["ema"]
            for p, pt in zip(critic.parameters(), target.parameters()):
                pt.mul_(tau).add_(p, alpha=1 - tau)
        if it % cfg["log_every"] == 0 or it == cfg["updates"]:
            rec = {"update": it, "imag_return": float(ro["reward"].detach().sum(1).mean()), "actor_loss": float(actor_loss.detach()),
                   "critic_loss": float(critic_loss.detach()), "entropy": float(ro["ent"].detach().mean()),
                   "mean_prop": float(ro["act"][..., 0].detach().mean()), "mean_remi": float(ro["act"][..., 1].detach().mean()),
                   **evaluate(), "elapsed_s": round(time.time() - t0, 1)}
            hist.append(rec)
            log(f"[policy] {rec}")
            if rec["eval_return"] > best["eval_return"]:
                best = {"update": it, "eval_return": rec["eval_return"], "state": copy.deepcopy(actor.state_dict())}
    actor.load_state_dict(best["state"])
    metrics = {"final_imag_return": hist[-1].get("imag_return", float("nan")), "updates": cfg["updates"],
               "initial_eval_return": hist[0]["eval_return"], "final_eval_return": hist[-1]["eval_return"],
               "best_eval_return": best["eval_return"], "best_update": best["update"],
               "train_time_s": round(time.time() - t0, 1), "history": hist, "mopo_beta": mopo_beta}
    actor.eval()
    return actor, metrics


def get_or_train_policy(world_model, wm_seed: int, seed: int, mopo_beta: float = 0.0, quick: bool = False,
                        allow_train: bool = False, data_version: str | None = None, device=None, log=print,
                        cases: D.CaseSet | None = None):
    """Load a policy trained in ``world_model`` from the registry, or train it (QUICK mode only)."""
    from . import registry
    from .reward import load_reward_config

    pcfg = load_policy_config(quick)
    rcfg = load_reward_config()
    run_cfg = policy_run_config(world_model, wm_seed, pcfg, rcfg, mopo_beta, quick)
    if not registry.exists(run_cfg, seed, data_version):
        if not allow_train:
            raise registry.MissingCheckpoint(f"Missing policy {run_cfg['name']} seed {seed}.\n"
                                             f"Run: {registry.train_command(run_cfg, seed, kind='policy')}")
        actor, metrics = train_policy(world_model, seed=seed, cfg=pcfg, reward_cfg=rcfg, data_version=data_version,
                                      device=device, mopo_beta=mopo_beta, cases=cases, log=log)
        registry.save(actor, run_cfg, seed, metrics, data_version, kind="policy")
    return registry.load_dir(registry.ckpt_dir(run_cfg, seed, data_version), utils.get_device(device))
