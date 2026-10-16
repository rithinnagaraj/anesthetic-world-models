#!/usr/bin/env python
"""Train one world model and save it to the registry.

    python scripts/train_world_model.py --model rssm --seed 0 [--quick] [--device cpu]
    python scripts/train_world_model.py --model hybrid_no_pk --seed 1        # ablation (by name)
    python scripts/train_world_model.py --config configs/models/phase/rssm_phase.yaml --seed 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import registry, utils  # noqa: E402
from awm.train import train_world_model  # noqa: E402


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)  # logs are redirected to files: write each line immediately
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="model name (configs/models/**)")
    g.add_argument("--config", help="path to a model config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="tiny CPU smoke-test config")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-version", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.max_steps=500")
    ap.add_argument("--force", action="store_true", help="retrain even if the checkpoint exists")
    args = ap.parse_args(argv)

    cfg = utils.load_model_config(args.config or args.model, quick=args.quick)
    cfg = utils.deep_merge(cfg, utils.parse_overrides(args.set))
    if cfg.get("family") == "pkpd":
        print("PKPDReference is not trained.")
        return
    d = registry.ckpt_dir(cfg, args.seed, args.data_version)
    if (d / "model.pt").exists() and not args.force:
        print(f"[skip] checkpoint exists: {d}")
        return
    model, metrics = train_world_model(cfg, args.seed, data_version=args.data_version, device=args.device)
    out = registry.save(model, cfg, args.seed, metrics, args.data_version)
    print(f"[saved] {out}  best val open-loop NLL {metrics['best_val_openloop_nll']:.4f}")


if __name__ == "__main__":
    main()
