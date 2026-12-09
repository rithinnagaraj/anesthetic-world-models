"""Seeding, configuration loading and hashing, and repository paths."""
from __future__ import annotations

import copy
import hashlib
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


# ----------------------------------------------------------------------------- paths

def repo_root() -> Path:
    """Repository root: $AWM_ROOT if set, else two levels above the installed package source."""
    env = os.environ.get("AWM_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def configs_dir() -> Path:
    return repo_root() / "configs"


def is_semisynth(data_version: str | None) -> bool:
    """E6 synthetic data versions: ``semisynth`` or ``semisynth_<arm>`` (e.g. semisynth_a1)."""
    return bool(data_version) and str(data_version).startswith("semisynth")


def data_dir(data_version: str | None = None) -> Path:
    """Processed-data directory. Synthetic versions live in data/<version> (E6); every other version
    lives in data/processed and is checked against its manifest by :mod:`awm.data`."""
    if is_semisynth(data_version):
        return repo_root() / "data" / str(data_version)
    return repo_root() / "data" / "processed"


def artifacts_dir() -> Path:
    return repo_root() / "artifacts"


def results_dir(experiment: str) -> Path:
    p = artifacts_dir() / "results" / experiment
    p.mkdir(parents=True, exist_ok=True)
    return p


def figures_dir(experiment: str) -> Path:
    p = artifacts_dir() / "figures" / experiment
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- seeding / device

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device: str | None = "auto") -> torch.device:
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    _cap_gpu_memory(dev)
    return dev


_GPU_CAPPED = False


def _cap_gpu_memory(dev: torch.device) -> None:
    """Optional cap on this process's share of GPU memory (env AWM_GPU_FRACTION, e.g. 0.3), so several
    jobs can share one GPU: the caching allocator then frees its cache instead of growing past the cap."""
    global _GPU_CAPPED
    frac = os.environ.get("AWM_GPU_FRACTION")
    if _GPU_CAPPED or not frac or dev.type != "cuda":
        return
    torch.cuda.set_per_process_memory_fraction(float(frac), dev.index or 0)
    _GPU_CAPPED = True


def make_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    g = torch.Generator(device=torch.device(device))
    g.manual_seed(int(seed))
    return g


# ----------------------------------------------------------------------------- configs

def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path) -> dict:
    """Load a YAML config, resolving ``inherit`` (a path or list of paths relative to the file)
    and ``apply_quick`` (merge the config's ``quick`` section and suffix the name with _quick)."""
    path = Path(path)
    raw = load_yaml(path)
    parents = raw.pop("inherit", None)
    cfg: dict = {}
    if parents:
        for p in [parents] if isinstance(parents, str) else parents:
            cfg = deep_merge(cfg, load_config(path.parent / p))
        # A child's quick section extends, not replaces, its parent's.
        quick = deep_merge(cfg.get("quick", {}), raw.pop("quick", {}) or {})
        cfg = deep_merge(cfg, raw)
        cfg["quick"] = quick
    else:
        cfg = raw
    if cfg.pop("apply_quick", False):
        cfg = make_quick(cfg)
    return cfg


def make_quick(cfg: dict) -> dict:
    """Tiny CPU smoke-test version of any model config (rule: quick mode within 15 min on CPU)."""
    if cfg.get("is_quick"):
        return cfg
    out = deep_merge(cfg, cfg.get("quick", {}) or {})
    out["quick"] = {}
    out["name"] = f"{cfg['name']}_quick"
    out["is_quick"] = True
    return out


def model_config_path(name: str) -> Path:
    """Find configs/models/**/<name>.yaml (main models, phase variants, ablations)."""
    root = configs_dir() / "models"
    for cand in [root / f"{name}.yaml", root / "phase" / f"{name}.yaml", root / "ablations" / f"{name}.yaml"]:
        if cand.exists():
            return cand
    matches = list(root.rglob(f"{name}.yaml"))
    if not matches:
        # Ablation files are named by variant (no_pk.yaml) while the model is hybrid_no_pk.
        for p in root.rglob("*.yaml"):
            if load_yaml(p).get("name") == name:
                return p
        raise FileNotFoundError(f"No model config named {name!r} under {root}")
    return matches[0]


def load_model_config(name_or_path: str | Path, quick: bool = False) -> dict:
    p = Path(name_or_path)
    path = p if p.suffix in (".yaml", ".yml") and p.exists() else model_config_path(str(name_or_path))
    cfg = load_config(path)
    if quick and cfg.get("family") != "pkpd":
        cfg = make_quick(cfg)
    return cfg


def config_hash(cfg: dict) -> str:
    """SHA-1 of the sorted YAML dump, first 10 hex characters."""
    dump = yaml.safe_dump(_plain(cfg), sort_keys=True, default_flow_style=False)
    return hashlib.sha1(dump.encode("utf-8")).hexdigest()[:10]


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def parse_overrides(items: list[str] | None) -> dict:
    """``["train.max_steps=10", "model.deter=64"]`` -> nested dict (values parsed as YAML)."""
    out: dict = {}
    for item in items or []:
        key, _, val = item.partition("=")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
