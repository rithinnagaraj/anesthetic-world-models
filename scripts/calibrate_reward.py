#!/usr/bin/env python
"""Set lambda_p and lambda_r in configs/reward.yaml from validation maintenance data so that the dose
terms are ~20% of the typical total penalty (research plan, "MDP definition").

    python scripts/calibrate_reward.py           # print the values
    python scripts/calibrate_reward.py --write   # also write them to configs/reward.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import data as D  # noqa: E402
from awm import utils  # noqa: E402
from awm.reward import calibrate_dose_weights, load_reward_config  # noqa: E402

HEADER = """# Reward (research plan: "MDP definition"). Fixed before E4 and identical for every world model.
#   r = -max(0,|BIS-50|-10)/10 - max(0,65-MAP)/10 - lambda_p*u_p - lambda_r*u_r - lambda_delta*||a_t - a_{t-1}||_1
# u_p, u_r are the scaled [0,1] drug rates. lambda_p / lambda_r were set by scripts/calibrate_reward.py so
# that dose terms are ~20% of the typical total penalty on validation data.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--data-version", default=None)
    args = ap.parse_args(argv)
    cfg = load_reward_config()
    cs = D.load_split("val", data_version=args.data_version, with_pk=False)
    obs, act = [], []
    for c in cs:
        m = (c.phase[:, 3] > 0.5) & (c.mask[:, 0] > 0) & (c.mask[:, 1] > 0)
        obs.append(c.obs[m])
        act.append(np.clip(c.act[m] / cs.norm.act_scale, 0, 1))
    new = calibrate_dose_weights(torch.as_tensor(np.concatenate(obs)), torch.as_tensor(np.concatenate(act)), cfg)
    print(f"state penalty per step {new['calibration_state_penalty']:.4f}; "
          f"lambda_p = {new['lambda_p']}, lambda_r = {new['lambda_r']}")
    if args.write:
        path = utils.configs_dir() / "reward.yaml"
        path.write_text(HEADER + yaml.safe_dump(new, sort_keys=False), encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
