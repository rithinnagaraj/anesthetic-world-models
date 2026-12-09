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
E6_MODELS = ["gru", "transformer", "rssm", "hybrid"]          # ensemble left out of E6 (cost)
E6_ARMS = ["semisynth_a1", "semisynth_a2", "semisynth_b"]
E5_VARIANTS = ["hybrid_residual_sees_dose", "hybrid_no_pk"]  # redesigned E5 (configs/criteria.yaml: E5)
E5_ARMS = ["semisynth_a2", "semisynth_b"]


E6P2_FAMILIES = ["gru", "transformer", "rssm", "hybrid", "hybrid_residual_sees_dose", "hybrid_no_pk"]  # criteria.yaml: E6_phase2


def world_jobs(models, seeds, dv=None):
    return [("world_model", m, s, 0, 0.0, dv) for m in models for s in seeds]


def policy_jobs(models, seeds, dv=None, betas=(0.0,), wm_seed=0):
    return [("policy", m, s, wm_seed, b, dv) for m in models for b in betas for s in seeds]


def best_wm_seed(model: str, dv: str, seeds=(0, 1, 2)) -> int:
    """E6 phase 2 rule (frozen in criteria.yaml): the world-model seed with the best validation open-loop
    NLL among ``seeds`` for this family and data version (lowest seed on ties)."""
    import json

    wcfg = utils.load_model_config(model)
    best = None
    for s in seeds:
        f = registry.ckpt_dir(wcfg, s, dv) / "metrics.json"
        if f.exists():
            v = json.loads(f.read_text(encoding="utf-8"))["best_val_openloop_nll"]
            if best is None or v < best[0]:
                best = (v, s)
    if best is None:
        raise FileNotFoundError(f"no {model} world model for {dv}")
    return best[1]


def phase2_jobs():
    return [j for dv in E5_ARMS for m in E6P2_FAMILIES for j in policy_jobs([m], range(3), dv, wm_seed=best_wm_seed(m, dv))]


GROUPS = {
    "main": world_jobs(MAIN_MODELS, range(5)),
    "phase": world_jobs(PHASE_MODELS, range(3)),
    "policies": policy_jobs(POLICY_WORLD_MODELS, range(3)) + policy_jobs([MOPO_MODEL], range(3), betas=MOPO_BETAS),
    "ablations": world_jobs(ABLATIONS, range(3)) + policy_jobs(ABLATIONS, range(3)),
    "semisynth": [j for dv in E6_ARMS for j in world_jobs(E6_MODELS, range(3), dv)],
    "e5": world_jobs(E5_VARIANTS, range(3)) + [j for dv in E5_ARMS for j in world_jobs(E5_VARIANTS, range(3), dv)],
    "phase2": None,  # E6 phase 2 policies; built on demand (needs the world-model checkpoints)
}


def group_jobs(name):
    return phase2_jobs() if name == "phase2" else GROUPS[name]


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
        jobs = group_jobs(gname)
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
