"""Shared fixtures: a synthetic processed dataset in an isolated repo root (AWM_ROOT)."""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import warnings
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", message=".*Gym.*")


def load_preprocess():
    spec = importlib.util.spec_from_file_location("preprocess", REPO / "scripts" / "preprocess.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["preprocess"] = mod
    spec.loader.exec_module(mod)
    return mod


def data_config_for_tests(root: Path) -> dict:
    from awm import utils

    cfg = utils.load_yaml(root / "configs" / "data.yaml")
    cfg["eval_sets"]["n_probes"] = 40
    return cfg


def clear_caches():
    from awm import data

    data.load_manifest.cache_clear()
    data._load_timeseries_cached.cache_clear()


@pytest.fixture(scope="session")
def synth_raw():
    from synthetic import make_dataset

    return make_dataset(n_cases=30, seed=0)


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory, synth_raw):
    root = tmp_path_factory.mktemp("awm_root")
    shutil.copytree(REPO / "configs", root / "configs")
    os.environ["AWM_ROOT"] = str(root)
    pre = load_preprocess()
    cases, trks, raws = synth_raw
    pre.run_pipeline(cases, trks, lambda cid: raws.get(cid), data_config_for_tests(root), root / "data" / "processed")
    clear_caches()
    yield root


@pytest.fixture(scope="session")
def splits(synth_root):
    from awm import data

    return {s: data.load_split(s) for s in ("train", "val")}


@pytest.fixture(scope="session")
def norm_stats(synth_root):
    from awm import data

    return data.load_norm_stats()


def gpu_available():
    import torch

    return torch.cuda.is_available()


def pytest_collection_modifyitems(config, items):
    if gpu_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
