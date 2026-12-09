"""Checkpoint registry keyed by model name, config hash, seed and data version (rule 4).

Layout: ``artifacts/checkpoints/{name}/{config_hash}/seed{n}/`` with ``model.pt``, ``config.yaml``,
``metrics.json`` and ``data_version.txt``. The data version is folded into the hashed config, so a
model trained on ``semisynth`` never collides with one trained on VitalDB.
"""
from __future__ import annotations

import builtins
import json
import shutil
from pathlib import Path

import pandas as pd
import torch
import yaml

from . import utils


class MissingCheckpoint(RuntimeError):
    pass


def checkpoints_root() -> Path:
    return utils.artifacts_dir() / "checkpoints"


def resolve_data_version(data_version: str | None) -> str:
    if utils.is_semisynth(data_version):
        return data_version
    from .data import current_version

    return current_version(data_version)


def keyed_config(cfg: dict, data_version: str | None) -> dict:
    out = {k: v for k, v in cfg.items() if k != "quick"}
    out["data_version"] = resolve_data_version(data_version)
    return out


def ckpt_dir(cfg: dict, seed: int, data_version: str | None) -> Path:
    kc = keyed_config(cfg, data_version)
    return checkpoints_root() / cfg["name"] / utils.config_hash(kc) / f"seed{seed}"


def exists(cfg: dict, seed: int, data_version: str | None = None) -> bool:
    return (ckpt_dir(cfg, seed, data_version) / "model.pt").exists()


def train_command(cfg: dict, seed: int, kind: str = "world_model") -> str:
    quick = bool(cfg.get("is_quick"))
    base = cfg["name"][: -len("_quick")] if quick and cfg["name"].endswith("_quick") else cfg["name"]
    q = " --quick" if quick else ""
    if kind == "policy":
        beta = cfg.get("mopo_beta", 0.0)
        mopo = f" --mopo-beta {beta}" if beta else ""
        ws = int(cfg.get("world_model_seed", 0) or 0)
        wms = f" --wm-seed {ws}" if ws else ""
        return f"python scripts/train_policy.py --world-model {cfg['world_model']} --seed {seed}{wms}{mopo}{q}"
    return f"python scripts/train_world_model.py --model {base} --seed {seed}{q}"


def save(module: torch.nn.Module, cfg: dict, seed: int, metrics: dict, data_version: str | None = None,
         kind: str = "world_model", extra: dict | None = None) -> Path:
    d = ckpt_dir(cfg, seed, data_version)
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    payload = {"state_dict": {k: v.detach().cpu() for k, v in module.state_dict().items()},
               "cfg": cfg, "seed": seed, "kind": kind, "norm_stats": getattr(module, "norm_stats", None),
               **(extra or {})}
    torch.save(payload, tmp / "model.pt")
    with open(tmp / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(keyed_config(cfg, data_version), f, sort_keys=True)
    with open(tmp / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)
    (tmp / "data_version.txt").write_text(resolve_data_version(data_version), encoding="utf-8")
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)
    return d


def load_dir(d: Path, device: str | torch.device = "cpu"):
    payload = torch.load(Path(d) / "model.pt", map_location="cpu", weights_only=False)
    cfg, kind = payload["cfg"], payload["kind"]
    if kind == "world_model":
        from .models import build_model

        module = build_model(cfg, payload["norm_stats"], seed=payload["seed"])
    elif kind == "policy":
        from .policy import build_actor

        module = build_actor(cfg, payload["norm_stats"])
    else:
        raise ValueError(f"unknown checkpoint kind {kind!r}")
    module.load_state_dict(payload["state_dict"])
    module.to(device).eval()
    module.registry_info = {"name": cfg["name"], "seed": payload["seed"], "path": str(d), "kind": kind,
                            "family": cfg.get("family"), "config_hash": Path(d).parent.name}
    return module


def load(name: str, seed: int, data_version: str | None = None, cfg_hash: str | None = None,
         device: str | torch.device = "cpu"):
    """Load by name. Without ``cfg_hash`` the hash of the current config file is used if it exists,
    otherwise the single trained hash for that name and data version."""
    dv = resolve_data_version(data_version)
    if cfg_hash is None:
        rows = list({"name": name, "seed": seed, "data_version": dv})
        if rows.empty:
            raise MissingCheckpoint(f"No checkpoint for {name} seed {seed} (data {dv}).")
        try:
            quick = name.endswith("_quick")
            cfg = utils.load_model_config(name[: -len("_quick")] if quick else name, quick=quick)
            h = utils.config_hash(keyed_config(cfg, dv))
            if h in set(rows["config_hash"]):
                cfg_hash = h
        except FileNotFoundError:
            pass
        if cfg_hash is None:
            if rows["config_hash"].nunique() > 1:
                raise ValueError(f"{name}: several config hashes {sorted(rows['config_hash'].unique())}; pass cfg_hash")
            cfg_hash = rows["config_hash"].iloc[0]
    return load_dir(checkpoints_root() / name / cfg_hash / f"seed{seed}", device)


def get_or_train(cfg: dict, seed: int, allow_train: bool = False, data_version: str | None = None,
                 device: str | torch.device | None = None, log=print):
    """Load a world model, or train it (only allowed in QUICK mode, rule 3)."""
    device = utils.get_device(device)
    if cfg.get("family") == "pkpd":
        from .data import load_norm_stats
        from .models import build_model

        m = build_model(cfg, load_norm_stats(data_version)).to(device).eval()
        m.registry_info = {"name": cfg["name"], "seed": 0, "path": None, "kind": "world_model", "family": "pkpd",
                           "config_hash": "reference"}
        return m
    d = ckpt_dir(cfg, seed, data_version)
    if not (d / "model.pt").exists():
        if not allow_train:
            raise MissingCheckpoint(f"Missing checkpoint {d}.\nRun: {train_command(cfg, seed)}")
        from .train import train_world_model

        model, metrics = train_world_model(cfg, seed, data_version=data_version, device=device, log=log)
        save(model, cfg, seed, metrics, data_version)
    return load_dir(d, device)


def list(filter: dict | None = None) -> pd.DataFrame:  # noqa: A001 - name fixed by the plan
    """Every checkpoint as a table (kind, name, family, config_hash, seed, data_version, is_quick, path,
    plus scalar metrics). ``filter`` is a dict of column -> value or list of values."""
    rows = []
    root = checkpoints_root()
    if root.exists():
        mfiles = sorted(builtins.list(root.glob("*/*/seed*/model.pt")) + builtins.list(root.glob("*/*/seed*/model.d3")))
        for mfile in mfiles:
            d = mfile.parent
            cfg = utils.load_yaml(d / "config.yaml")
            metrics = {}
            if (d / "metrics.json").exists():
                with open(d / "metrics.json", encoding="utf-8") as f:
                    metrics = {k: v for k, v in json.load(f).items() if isinstance(v, (int, float, str))}
            kind = "baseline" if "baseline" in cfg else ("policy" if "world_model" in cfg else "world_model")
            rows.append({"kind": kind, "name": cfg["name"],
                         "family": cfg.get("family"), "config_hash": d.parent.name, "seed": int(d.name[4:]),
                         "data_version": cfg.get("data_version"), "is_quick": bool(cfg.get("is_quick", False)),
                         "path": str(d), **{f"metric_{k}": v for k, v in metrics.items()}})
    df = pd.DataFrame(rows, columns=None if rows else ["kind", "name", "family", "config_hash", "seed",
                                                         "data_version", "is_quick", "path"])
    for k, v in (filter or {}).items():
        vals = v if isinstance(v, (builtins.list, tuple, set)) else [v]
        df = df[df[k].isin(vals)]
    return df.reset_index(drop=True)


def load_world_models(names: list, seeds: list, quick: bool = False, data_version: str | None = None,
                      device=None, log=print) -> dict:
    """Load (name, seed) -> model for every combination; PK/PD reference is seed 0 only.

    Outside QUICK mode, missing checkpoints raise one error listing every command to run.
    """
    out, missing = {}, []
    for name in names:
        cfg = utils.load_model_config(name, quick=quick)
        for seed in ([0] if cfg.get("family") == "pkpd" else seeds):
            try:
                out[(name, seed)] = get_or_train(cfg, seed, allow_train=quick, data_version=data_version,
                                                 device=device, log=log)
            except MissingCheckpoint:
                missing.append(train_command(cfg, seed) + (f" --data-version {data_version}" if data_version else ""))
    if missing:
        raise MissingCheckpoint("Missing checkpoints. Run:\n  " + "\n  ".join(missing))
    return out
