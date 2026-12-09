"""Behavior cloning, continuous CQL and fitted Q evaluation on real transitions (d3rlpy 2.x).

Transitions come from maintenance segments: observation = obs_features at step t, action = the
clinician's scaled rates at t+1, reward = reward(obs_{t+1}, a_{t+1}, a_t). Actions are stored in
[-1, 1] (d3rlpy's tanh policies) and mapped back to [0, 1] by the wrappers, which expose the same
``act(features)`` method as :class:`awm.policy.Actor`.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import data as D
from . import registry, utils
from .reward import load_reward_config, reward

warnings.filterwarnings("ignore", message=".*Gym.*")


def _quiet_d3rlpy():
    """d3rlpy logs every epoch through structlog; keep warnings and errors only."""
    import logging

    import d3rlpy  # noqa: F401  (configure after d3rlpy sets up its own logger)
    import structlog

    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))


_quiet_d3rlpy()


# ============================================================================ transitions

def _ffill_obs(c: D.Case) -> np.ndarray:
    df = pd.DataFrame(np.where(c.mask > 0, c.obs, np.nan))
    filled = df.ffill().to_numpy()
    mean = c.obs[c.mask > 0].mean() if (c.mask > 0).any() else 0.0
    return np.where(np.isnan(filled), np.nanmean(filled, axis=0) if np.isfinite(filled).any() else mean, filled)


def build_transitions(cases: D.CaseSet, reward_cfg: dict | None = None) -> dict:
    """Episode arrays from maintenance segments (one episode per case segment)."""
    reward_cfg = reward_cfg or load_reward_config()
    norm = cases.norm
    k = D.FEATURE_STEPS
    obs_l, act_l, rew_l, term_l, tout_l, meta = [], [], [], [], [], []
    for c in cases:
        maint = np.flatnonzero(c.phase[:, 3] > 0.5)
        if len(maint) < 2:
            continue
        t0, t1 = max(int(maint[0]), k - 1), int(maint[-1]) - 1   # t in [t0, t1]; next step t+1 <= last
        if t1 - t0 < 1:
            continue
        ts = np.arange(t0, t1 + 1)
        win = ts[:, None] + np.arange(-k + 1, 1)[None, :]
        o = torch.as_tensor(c.obs[win]), torch.as_tensor(c.mask[win]), torch.as_tensor(c.act[win])
        cov = torch.as_tensor(np.repeat(c.cov_raw[None], len(ts), 0))
        feats = D.obs_features(o[0], o[1], o[2], cov, norm).numpy()
        a_next = np.clip(c.act[ts + 1] / norm.act_scale, 0, 1)
        a_cur = np.clip(c.act[ts] / norm.act_scale, 0, 1)
        obs_f = _ffill_obs(c)
        r = reward(torch.as_tensor(obs_f[ts + 1]), torch.as_tensor(a_next), torch.as_tensor(a_cur), reward_cfg).numpy()
        n = len(ts)
        term = np.zeros(n, np.float32)
        tout = np.zeros(n, np.float32)
        tout[-1] = 1.0
        obs_l.append(feats.astype(np.float32))
        act_l.append((2 * a_next - 1).astype(np.float32))
        rew_l.append(r.astype(np.float32))
        term_l.append(term)
        tout_l.append(tout)
        meta.append(pd.DataFrame({"caseid": c.caseid, "subjectid": c.subjectid, "step": ts,
                                  "bis": c.obs[ts, 0], "m_bis": c.mask[ts, 0], "map": c.obs[ts, 1],
                                  "m_map": c.mask[ts, 1], "a_cur_p": a_cur[:, 0], "a_cur_r": a_cur[:, 1],
                                  "a_next_p": a_next[:, 0], "a_next_r": a_next[:, 1],
                                  "episode_start": np.arange(n) == 0}))
    if not obs_l:
        raise RuntimeError("No maintenance transitions")
    return {"observations": np.concatenate(obs_l), "actions": np.concatenate(act_l), "rewards": np.concatenate(rew_l),
            "terminals": np.concatenate(term_l), "timeouts": np.concatenate(tout_l), "meta": pd.concat(meta, ignore_index=True)}


def to_mdp_dataset(tr: dict):
    import d3rlpy

    return d3rlpy.dataset.MDPDataset(tr["observations"], tr["actions"], tr["rewards"], tr["terminals"],
                                     tr["timeouts"], action_space=d3rlpy.ActionSpace.CONTINUOUS)


# ============================================================================ policies

class BaselinePolicy:
    """Wraps a d3rlpy algorithm with ``act(features) -> scaled actions in [0, 1]``."""

    def __init__(self, algo, name: str):
        self.algo, self.name = algo, name

    def act(self, feats: torch.Tensor) -> torch.Tensor:
        a = self.algo.predict(feats.detach().cpu().numpy().astype(np.float32))
        return torch.as_tensor((np.clip(a, -1, 1) + 1) / 2, dtype=feats.dtype, device=feats.device)

    def to(self, device):
        return self


class _ImplShim:
    def __init__(self, policy, device):
        self.policy, self.device = policy, device

    def predict_best_action(self, x: torch.Tensor) -> torch.Tensor:
        return 2 * self.policy.act(x.to(self.device)).to(x.device) - 1


class _AlgoShim:
    """Lets d3rlpy's FQE evaluate any object with ``act(features)`` (it only calls
    ``algo.impl.predict_best_action``)."""

    def __init__(self, policy, device="cpu"):
        self.impl = _ImplShim(policy, device)
        self.policy = policy

    def predict(self, x):
        return (2 * self.policy.act(torch.as_tensor(x)) - 1).cpu().numpy()


def _fit_kwargs(n_steps: int, name: str) -> dict:
    import d3rlpy

    return dict(n_steps=n_steps, n_steps_per_epoch=max(1, n_steps), show_progress=False, experiment_name=name,
                with_timestamp=False, logger_adapter=d3rlpy.logging.NoopAdapterFactory(), save_interval=10**9)


def _device_arg(device) -> str | bool:
    dev = utils.get_device(device)
    return "cuda:0" if dev.type == "cuda" else False


def train_bc(train_tr: dict, cfg: dict, seed: int = 0, device=None):
    import d3rlpy

    utils.seed_everything(seed)
    d3rlpy.seed(seed)
    algo = d3rlpy.algos.BCConfig(batch_size=cfg["batch_size"], learning_rate=cfg["lr"],
                                 policy_type="deterministic").create(device=_device_arg(device))
    algo.fit(to_mdp_dataset(train_tr), **_fit_kwargs(cfg["steps"], f"bc_s{seed}"))
    return algo


def train_cql(train_tr: dict, alpha: float, cfg: dict, seed: int = 0, device=None):
    import d3rlpy

    utils.seed_everything(seed)
    d3rlpy.seed(seed)
    algo = d3rlpy.algos.CQLConfig(batch_size=cfg["batch_size"], conservative_weight=alpha).create(
        device=_device_arg(device))
    algo.fit(to_mdp_dataset(train_tr), **_fit_kwargs(cfg["steps"], f"cql_a{alpha}_s{seed}"))
    return algo


def fqe_value(policy, eval_tr: dict, cfg: dict, seed: int = 0, device=None) -> dict:
    """Fitted Q evaluation of any ``act(features)`` policy on held-out transitions.

    Returns the mean estimated value over episode-initial states and over all states.
    """
    import d3rlpy

    utils.seed_everything(seed)
    d3rlpy.seed(seed)
    dev = utils.get_device(device)
    algo = policy.algo if isinstance(policy, BaselinePolicy) else _AlgoShim(policy, dev)
    fqe = d3rlpy.ope.FQE(algo=algo, config=d3rlpy.ope.FQEConfig(batch_size=cfg["batch_size"], learning_rate=cfg["lr"],
                                                                gamma=cfg["gamma"]), device=_device_arg(device))
    fqe.fit(to_mdp_dataset(eval_tr), **_fit_kwargs(cfg["steps"], f"fqe_s{seed}"))
    obs = eval_tr["observations"]
    with torch.no_grad():
        a = (2 * policy.act(torch.as_tensor(obs, device=dev)) - 1).cpu().numpy()
    q = fqe.predict_value(obs, a)
    start = eval_tr["meta"]["episode_start"].to_numpy()
    return {"fqe_initial": float(q[start].mean()), "fqe_all": float(q.mean())}


# ============================================================================ registry

def baseline_config(kind: str, cfg: dict, extra: dict | None = None) -> dict:
    return {"name": kind, "family": kind, "baseline": kind, "settings": cfg, **(extra or {})}


def save_baseline(algo, bcfg: dict, seed: int, metrics: dict, data_version=None) -> Path:
    d = registry.ckpt_dir(bcfg, seed, data_version)
    d.mkdir(parents=True, exist_ok=True)
    algo.save(str(d / "model.d3"))
    utils_cfg = registry.keyed_config(bcfg, data_version)
    import yaml

    with open(d / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(utils_cfg, f, sort_keys=True)
    with open(d / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)
    (d / "data_version.txt").write_text(registry.resolve_data_version(data_version), encoding="utf-8")
    return d


def load_baseline(bcfg: dict, seed: int, data_version=None, device=None) -> BaselinePolicy | None:
    import d3rlpy

    p = registry.ckpt_dir(bcfg, seed, data_version) / "model.d3"
    if not p.exists():
        return None
    algo = d3rlpy.load_learnable(str(p), device=_device_arg(device))
    return BaselinePolicy(algo, bcfg["name"])


def get_or_train_baselines(train_cases: D.CaseSet, val_cases: D.CaseSet, quick: bool = False, seed: int = 0,
                           data_version=None, device=None, log=print) -> dict:
    """BC and CQL (weight chosen by validation FQE), cached in the registry. Returns name -> policy
    plus a 'selection' table of CQL candidates."""
    from .policy import load_policy_config

    pcfg = load_policy_config()
    bl = pcfg["baselines"]
    if quick:
        bl = utils.deep_merge({k: v for k, v in bl.items() if k != "quick"}, bl.get("quick", {}))
    tr_train = build_transitions(train_cases)
    tr_val = build_transitions(val_cases)
    out = {}
    bc_cfg = baseline_config("bc" + ("_quick" if quick else ""), bl["bc"])
    bc = load_baseline(bc_cfg, seed, data_version, device)
    if bc is None:
        log("[baselines] training behavior cloning")
        algo = train_bc(tr_train, bl["bc"], seed, device)
        save_baseline(algo, bc_cfg, seed, {"steps": bl["bc"]["steps"]}, data_version)
        bc = BaselinePolicy(algo, bc_cfg["name"])
    out["bc"] = bc

    cql_name = "cql" + ("_quick" if quick else "")
    sel = []
    best, best_v = None, -np.inf
    for alpha in bl["cql"]["alphas"]:
        ccfg = baseline_config(cql_name, {k: v for k, v in bl["cql"].items() if k != "alphas"}, {"alpha": alpha})
        pol = load_baseline(ccfg, seed, data_version, device)
        mpath = registry.ckpt_dir(ccfg, seed, data_version) / "metrics.json"
        if pol is None:
            log(f"[baselines] training CQL alpha={alpha}")
            algo = train_cql(tr_train, alpha, bl["cql"], seed, device)
            pol = BaselinePolicy(algo, cql_name)
            v = fqe_value(pol, tr_val, bl["fqe"], seed, device)
            save_baseline(algo, ccfg, seed, {"alpha": alpha, **v}, data_version)
        else:
            with open(mpath, encoding="utf-8") as f:
                v = json.load(f)
        sel.append({"alpha": alpha, **{k: v[k] for k in ("fqe_initial", "fqe_all")}})
        if v["fqe_initial"] > best_v:
            best, best_v = pol, v["fqe_initial"]
    out["cql"] = best
    out["selection"] = pd.DataFrame(sel)
    return out


def _act_numpy(policy, obs: np.ndarray) -> np.ndarray:
    """Actions for numpy features, on whatever device the policy lives (baselines take any device)."""
    params = list(policy.parameters()) if hasattr(policy, "parameters") else []
    dev = params[0].device if params else torch.device("cpu")
    with torch.no_grad():
        return policy.act(torch.as_tensor(obs, device=dev)).cpu().numpy()


def clinician_agreement(policy, tr: dict) -> dict:
    """Mean absolute difference from the clinician's next action (scaled units) and the share of
    steps where the policy changes each dose in the same direction as the clinician."""
    a = _act_numpy(policy, tr["observations"])
    m = tr["meta"]
    clin_next = m[["a_next_p", "a_next_r"]].to_numpy()
    cur = m[["a_cur_p", "a_cur_r"]].to_numpy()
    mad = np.abs(a - clin_next).mean(0)
    same = (np.sign(np.round(a - cur, 3)) == np.sign(np.round(clin_next - cur, 3))).mean(0)
    return {"mad_prop": float(mad[0]), "mad_remi": float(mad[1]), "same_dir_prop": float(same[0]),
            "same_dir_remi": float(same[1])}


def safety_checks(policy, tr: dict) -> dict:
    """Share of states with BIS < 40 where propofol is increased; MAP < 65 where remifentanil is increased."""
    a = _act_numpy(policy, tr["observations"])
    m = tr["meta"]
    low_bis = (m["m_bis"] > 0) & (m["bis"] < 40)
    low_map = (m["m_map"] > 0) & (m["map"] < 65)
    up_p = a[:, 0] > m["a_cur_p"].to_numpy() + 1e-3
    up_r = a[:, 1] > m["a_cur_r"].to_numpy() + 1e-3
    return {"frac_prop_up_when_bis_lt40": float(up_p[low_bis].mean()) if low_bis.any() else np.nan,
            "frac_remi_up_when_map_lt65": float(up_r[low_map].mean()) if low_map.any() else np.nan,
            "n_bis_lt40": int(low_bis.sum()), "n_map_lt65": int(low_map.sum())}
