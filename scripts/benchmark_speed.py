#!/usr/bin/env python
"""Measure training speed under the current machine load, without saving anything.

    python scripts/benchmark_speed.py --models gru rssm rssm_ensemble hybrid transformer [--steps 40]

For each model: training steps per second (after warm-up) and the time of one validation check,
then the projected time per 2,000 steps and per run (assuming early stopping near 38,000 steps,
as gru seed 0 did).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import data as D  # noqa: E402
from awm import utils  # noqa: E402
from awm.evaluation import openloop_nll  # noqa: E402
from awm.models import build_model  # noqa: E402


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["gru", "rssm", "rssm_ensemble", "hybrid", "transformer"])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--run-steps", type=int, default=38000, help="assumed steps per run for the projection")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = utils.get_device(args.device)
    print(f"device {device}; loading data ...")
    train_cases, val_cases = D.load_split("train"), D.load_split("val")
    norm = D.load_norm_stats()
    anchors_all = D.load_anchors("val")
    print(f"{'model':16s} {'steps/s':>8s} {'val check s':>12s} {'min / 2k steps':>15s} {'h / run':>8s}")
    for name in args.models:
        cfg = utils.load_model_config(name, quick=args.quick)
        t = cfg["train"]
        utils.seed_everything(0)
        model = build_model(cfg, norm).to(device)
        ds = D.SequenceDataset(train_cases, t["seq_len"], t["stride"], cfg["model"].get("enc_steps", 120))
        loader = iter(DataLoader(ds, batch_size=t["batch_size"], shuffle=True, drop_last=True))
        opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
        use_amp = device.type == "cuda"

        def step():
            batch = {k: v.to(device) for k, v in next(loader).items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model.loss(batch)
            opt.zero_grad(set_to_none=True)
            out["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()

        model.train()
        for _ in range(args.warmup):
            step()
        sync(device)
        t0 = time.time()
        for _ in range(args.steps):
            step()
        sync(device)
        sps = args.steps / (time.time() - t0)

        rng = np.random.default_rng(0)
        anchors = anchors_all.iloc[np.sort(rng.choice(len(anchors_all), min(t["val_windows"], len(anchors_all)), replace=False))]
        vb = D.window_batch(val_cases, anchors, t["val_history"], t["val_horizon"], cfg["model"].get("enc_steps", 120),
                            device=device)
        sync(device)
        t0 = time.time()
        openloop_nll(model, vb, n_samples=t["val_samples"], seed=0)
        sync(device)
        val_s = time.time() - t0
        per_2k = (t["eval_every"] / sps + val_s) / 60
        per_run = per_2k * args.run_steps / t["eval_every"] / 60
        print(f"{name:16s} {sps:8.2f} {val_s:12.1f} {per_2k:15.1f} {per_run:8.1f}")
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
