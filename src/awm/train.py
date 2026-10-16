"""World-model training loop (implementation plan: ``train.py``).

Adam, gradient clipping, bf16 autocast on GPU. Every ``eval_every`` steps: validation 15-minute
open-loop NLL on a fixed set of validation anchors; the best checkpoint is kept and training stops
after ``patience`` checks without improvement.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import data as D
from . import utils
from .evaluation import openloop_nll
from .models import build_model


def _maybe_wandb(cfg: dict, seed: int):
    if not cfg.get("wandb"):
        return None
    try:
        import wandb

        return wandb.init(project="vitaldb-wm", name=f"{cfg['name']}-s{seed}", config=cfg, reinit=True)
    except Exception:
        return None


def train_world_model(cfg: dict, seed: int, data_version: str | None = None, device=None, log=print,
                      train_cases: D.CaseSet | None = None, val_cases: D.CaseSet | None = None):
    """Train one world model. Returns (model with the best weights, metrics dict)."""
    device = utils.get_device(device)
    utils.seed_everything(seed)
    t = cfg["train"]
    train_cases = train_cases or D.load_split("train", data_version=data_version)
    val_cases = val_cases or D.load_split("val", data_version=data_version)
    norm_stats = D.load_norm_stats(data_version)
    model = build_model(cfg, norm_stats, seed=seed).to(device)
    utils.seed_everything(seed)
    enc_steps = cfg["model"].get("enc_steps", 120)

    ds = D.SequenceDataset(train_cases, t["seq_len"], t["stride"], enc_steps=enc_steps)
    if len(ds) == 0:
        raise RuntimeError(f"No training windows of length {t['seq_len']}")
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=min(t["batch_size"], len(ds)), shuffle=True, drop_last=True,
                        generator=gen, num_workers=t.get("num_workers", 0))

    # Fixed validation windows for the early-stopping criterion.
    anchors = D.load_anchors("val", data_version=data_version)
    anchors = anchors[anchors["caseid"].isin(val_cases.by_id.keys())]
    rng = np.random.default_rng(seed)
    if len(anchors) > t["val_windows"]:
        anchors = anchors.iloc[np.sort(rng.choice(len(anchors), t["val_windows"], replace=False))]
    val_batch = D.window_batch(val_cases, anchors, t["val_history"], t["val_horizon"], enc_steps, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    use_amp = device.type == "cuda"
    run = _maybe_wandb(cfg, seed)
    best, best_state, best_step, bad = float("inf"), None, 0, 0
    hist, step, t0 = [], 0, time.time()
    log(f"[train] {cfg['name']} seed {seed}: {sum(p.numel() for p in model.parameters()):,} params, "
        f"{len(ds)} windows, device {device}")
    done = False
    while not done:
        for batch in loader:
            step += 1
            model.train()
            if hasattr(model, "set_step"):
                model.set_step(step)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model.loss(batch)
            opt.zero_grad(set_to_none=True)
            out["total"].backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            if step % t["eval_every"] == 0 or step == t["max_steps"]:
                v = openloop_nll(model, val_batch, n_samples=t["val_samples"], seed=seed)
                rec = {"step": step, "val_openloop_nll": v, "elapsed_s": round(time.time() - t0, 1),
                       "grad_norm": float(gn), **{f"train_{k}": float(x.detach()) for k, x in out.items()}}
                hist.append(rec)
                log(f"[train] {rec}")
                if run is not None:
                    run.log(rec)
                if v < best:
                    best, best_step, bad = v, step, 0
                    best_state = copy.deepcopy({k: x.detach().cpu() for k, x in model.state_dict().items()})
                else:
                    bad += 1
                if bad >= t["patience"]:
                    log(f"[train] early stop at step {step} (best {best:.4f} at {best_step})")
                    done = True
            if step >= t["max_steps"]:
                done = True
            if done:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if run is not None:
        run.finish()
    metrics = {"best_val_openloop_nll": best, "best_step": best_step, "steps": step,
               "train_time_s": round(time.time() - t0, 1), "n_params": sum(p.numel() for p in model.parameters()),
               "history": hist}
    return model, metrics
