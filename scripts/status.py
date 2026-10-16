#!/usr/bin/env python
"""Show which checkpoints exist and which are missing, per training group.

    python scripts/status.py                    # all groups
    python scripts/status.py --group main
    python scripts/status.py --group main --commands   # print commands for missing jobs (train_all.sh)

This file is the single definition of the training groups used by train_all.sh.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import registry, utils  # noqa: E402

MAIN_MODELS = ["gru", "transformer", "rssm", "rssm_ensemble", "hybrid"]
PHASE_MODELS = ["gru_phase", "transformer_phase", "rssm_phase"]
ABLATIONS = ["hybrid_no_pk", "hybrid_no_patient_latent", "hybrid_deterministic_residual", "hybrid_no_phase",
             "hybrid_residual_sees_dose"]
POLICY_WORLD_MODELS = MAIN_MODELS + ["pkpd"]
MOPO_MODEL, MOPO_BETAS = "rssm_ensemble", [0.5, 1.0, 2.0]


def world_jobs(models, seeds, dv=None):
    return [("world_model", m, s, 0, 0.0, dv) for m in models for s in seeds]


def policy_jobs(models, seeds, dv=None, betas=(0.0,)):
    return [("policy", m, s, 0, b, dv) for m in models for b in betas for s in seeds]


GROUPS = {
    "main": world_jobs(MAIN_MODELS, range(5)),
    "phase": world_jobs(PHASE_MODELS, range(3)),
    "policies": policy_jobs(POLICY_WORLD_MODELS, range(3)) + policy_jobs([MOPO_MODEL], range(3), betas=MOPO_BETAS),
    "ablations": world_jobs(ABLATIONS, range(3)) + policy_jobs(ABLATIONS, range(3)),
    "semisynth": world_jobs(MAIN_MODELS, range(3), "semisynth") + policy_jobs(POLICY_WORLD_MODELS, range(3), "semisynth"),
}


def job_status(job, quick=False):
    kind, model, seed, wm_seed, beta, dv = job
    wcfg = utils.load_model_config(model, quick=quick)
    try:
        if kind == "world_model":
            ok = registry.exists(wcfg, seed, dv)
            cmd = registry.train_command(wcfg, seed)
        else:
            from awm.policy import load_policy_config, policy_run_config_from_cfg
            from awm.reward import load_reward_config

            pc = policy_run_config_from_cfg(wcfg, wm_seed, load_policy_config(quick), load_reward_config(), beta,
                                            quick, dv)
            ok = registry.exists(pc, seed, dv)
            cmd = registry.train_command(pc, seed, kind="policy")
    except FileNotFoundError as e:  # no processed data for this version yet
        ok, cmd = False, None
        if kind == "world_model":
            cmd = registry.train_command(wcfg, seed)
    if cmd and dv:
        cmd += f" --data-version {dv}"
    return ok, cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", choices=list(GROUPS), default=None)
    ap.add_argument("--commands", action="store_true", help="print only the commands of missing jobs")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    groups = [args.group] if args.group else list(GROUPS)
    for gname in groups:
        jobs = GROUPS[gname]
        res = [(j, *job_status(j, args.quick)) for j in jobs]
        if args.commands:
            for _, ok, cmd in res:
                if not ok and cmd:
                    print(cmd + (" --quick" if args.quick and "--quick" not in cmd else ""))
            continue
        n_ok = sum(ok for _, ok, _ in res)
        print(f"== {gname}: {n_ok}/{len(jobs)} present")
        for (kind, model, seed, _, beta, dv), ok, cmd in res:
            tag = "ok     " if ok else "MISSING"
            extra = f" mopo={beta:g}" if beta else ""
            print(f"  [{tag}] {kind:11s} {model:32s} seed {seed}{extra}{' (' + dv + ')' if dv else ''}")


if __name__ == "__main__":
    main()
