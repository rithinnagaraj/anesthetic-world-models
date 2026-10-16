#!/usr/bin/env python
"""Train a policy in imagination inside a frozen world model and save it to the registry.

    python scripts/train_policy.py --world-model rssm --seed 0 [--wm-seed 0] [--mopo-beta 1.0] [--quick]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import registry, utils  # noqa: E402
from awm.policy import get_or_train_policy, load_policy_config, policy_run_config  # noqa: E402
from awm.reward import load_reward_config  # noqa: E402


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)  # logs are redirected to files: write each line immediately
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world-model", required=True, help="world-model name (e.g. rssm, hybrid, pkpd)")
    ap.add_argument("--wm-seed", type=int, default=0, help="seed of the frozen world model")
    ap.add_argument("--seed", type=int, default=0, help="policy seed")
    ap.add_argument("--mopo-beta", type=float, default=0.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-version", default=None)
    args = ap.parse_args(argv)

    if not load_reward_config().get("calibrated"):
        print("[warning] reward.yaml is not calibrated; run scripts/calibrate_reward.py --write before E4 runs.")
    device = utils.get_device(args.device)
    wcfg = utils.load_model_config(args.world_model, quick=args.quick)
    wm = registry.get_or_train(wcfg, args.wm_seed, allow_train=args.quick, data_version=args.data_version,
                               device=device)
    run_cfg = policy_run_config(wm, args.wm_seed, load_policy_config(args.quick), load_reward_config(),
                                args.mopo_beta, args.quick)
    if registry.exists(run_cfg, args.seed, args.data_version):
        print(f"[skip] policy exists: {registry.ckpt_dir(run_cfg, args.seed, args.data_version)}")
        return
    get_or_train_policy(wm, args.wm_seed, args.seed, args.mopo_beta, quick=args.quick, allow_train=True,
                        data_version=args.data_version, device=device)
    print(f"[saved] {registry.ckpt_dir(run_cfg, args.seed, args.data_version)}")


if __name__ == "__main__":
    main()
