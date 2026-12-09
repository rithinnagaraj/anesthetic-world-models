#!/usr/bin/env python
"""Time policy-training updates inside each frozen world model, without saving anything.

    python scripts/benchmark_policy.py [--models pkpd gru rssm transformer hybrid rssm_ensemble] [--updates 300]

Prints milliseconds per update and the projected time for 50,000 / 20,000 / 10,000 updates.
Run it while no other jobs use the GPU, so the numbers are for one process alone.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import data as D  # noqa: E402
from awm import registry, utils  # noqa: E402
from awm.policy import load_policy_config, train_policy  # noqa: E402


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["pkpd", "gru", "rssm", "transformer", "hybrid", "rssm_ensemble"])
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=None, help="print the training/evaluation curve every N updates")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = utils.get_device(args.device)
    print(f"device {device}; loading training cases ...")
    cases = D.load_split("train")
    print(f"{'world model':16s} {'ms/update':>10s} {'50k upd (h)':>12s} {'20k upd (h)':>12s} {'10k upd (h)':>12s}")
    for name in args.models:
        wm = registry.get_or_train(utils.load_model_config(name), 0, allow_train=False, device=device)
        cfg = load_policy_config()
        cfg["updates"] = args.updates
        cfg["log_every"] = args.log_every or 10**9
        keys = ("update", "eval_return", "eval_mean_prop", "eval_mean_remi", "eval_mean_bis", "imag_return", "entropy")

        def show(msg: str) -> None:
            if args.log_every:
                rec = ast.literal_eval(msg.split(" ", 1)[1])  # the record printed by train_policy
                print(f"  [{name}] " + "  ".join(f"{k}={rec[k]:.3f}" if isinstance(rec.get(k), float) else f"{k}={rec.get(k)}"
                                                  for k in keys if k in rec))

        _, metrics = train_policy(wm, seed=0, cfg=cfg, cases=cases, device=device, log=show)
        per = metrics["train_time_s"] / args.updates  # training loop only (excludes the start-state pool)
        print(f"{name:16s} {per * 1000:10.1f} {per * 50000 / 3600:12.1f} {per * 20000 / 3600:12.1f} {per * 10000 / 3600:12.1f}")
        del wm


if __name__ == "__main__":
    main()
