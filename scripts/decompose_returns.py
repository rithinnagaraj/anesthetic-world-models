#!/usr/bin/env python
"""Split every E4 cross-evaluation return into its reward terms (BIS band, MAP floor, propofol,
remifentanil, dose changes), re-running exactly the rollouts of evaluation.cross_evaluate.

    python scripts/decompose_returns.py [--split val] [--device auto]

Writes artifacts/results/E4/return_components.parquet (one row per policy, judge, start) and checks
that the terms add up to the returns already saved in returns.parquet.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import baselines, registry, utils  # noqa: E402
from awm import data as D  # noqa: E402
from awm.policy import (get_or_train_policy, history_buffer, imagine_rollout, index_state,  # noqa: E402
                        observe_batch, sample_start_points)
from awm.reward import components, load_reward_config  # noqa: E402

WORLD_MODELS = ["gru", "transformer", "rssm", "rssm_ensemble", "hybrid", "pkpd"]
MOPO_MODEL, MOPO_BETAS, SEEDS = "rssm_ensemble", [0.5, 1.0, 2.0], [0, 1, 2]


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n-start", type=int, default=500)
    ap.add_argument("--horizon", type=int, default=180)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = utils.get_device(args.device)
    rcfg = load_reward_config()
    print("reward:", {k: rcfg[k] for k in ("lambda_p", "lambda_r", "lambda_delta", "calibrated")})
    train_cases = D.load_split("train")
    val_cases = D.load_split("val")
    eval_cases = D.load_split(args.split, final=args.split == "test")
    wms = registry.load_world_models(WORLD_MODELS, [0], device=device)
    policies = {}
    for name in WORLD_MODELS:
        wm = wms[(name, 0)]
        for beta in [0.0] + (MOPO_BETAS if name == MOPO_MODEL else []):
            for s in SEEDS:
                pol = get_or_train_policy(wm, 0, s, beta, device=device, cases=train_cases, log=lambda *a: None)
                policies[f"{pol.registry_info['name']}_s{s}"] = pol
    bl = baselines.get_or_train_baselines(train_cases, val_cases, device=device, log=print)
    policies.update({"bc": bl["bc"], "cql": bl["cql"]})
    judges = {m.registry_info["name"]: m for m in wms.values()}

    # Same start states, chunks and generators as evaluation.cross_evaluate (seed 0, chunk 256).
    starts = sample_start_points(eval_cases, args.n_start, 60, seed=0)
    chunk, rows = 256, []
    w = {"bis": 1.0, "map": 1.0, "prop": rcfg["lambda_p"], "remi": rcfg["lambda_r"], "delta": rcfg["lambda_delta"]}
    for jname, judge in judges.items():
        judge.eval()
        batch = D.window_batch(eval_cases, starts, 60, 0, 120, device=device)
        state = observe_batch(judge, batch, chunk)
        buf = history_buffer(batch)
        norm = D.Normalizer(judge.norm_stats)
        B = batch["obs"].shape[0]
        for pname, pol in policies.items():
            if hasattr(pol, "to"):
                pol.to(device)
            parts = []
            for ci, i in enumerate(range(0, B, chunk)):
                idx = torch.arange(i, min(B, i + chunk), device=device)
                sub = index_state(buf, idx)
                with torch.no_grad():
                    ro = imagine_rollout(judge, index_state(state, idx), pol, sub, H=args.horizon,
                                         generator=utils.make_generator(ci, device), reward_cfg=rcfg,
                                         deterministic=True, collect_latent=False)
                prev = torch.cat([norm.act(sub["act"][:, -1]).clamp(0, 1).unsqueeze(1), ro["act"][:, :-1]], 1)
                c = components(ro["obs"], ro["act"], prev, rcfg)
                bis, mapv = ro["obs"][..., 0], ro["obs"][..., 1]
                d = {f"pen_{k}": (w[k] * v).sum(1) for k, v in c.items()}
                d.update({"return": ro["reward"].sum(1), "frac_bis_lt40": (bis < 40).float().mean(1),
                          "frac_bis_gt60": (bis > 60).float().mean(1), "frac_map_lt65": (mapv < 65).float().mean(1),
                          "mean_abs_dbis": bis.diff(dim=1).abs().mean(1),
                          "mean_abs_dact": (ro["act"] - prev).abs().sum(-1).mean(1)})
                parts.append({k: v.cpu().numpy() for k, v in d.items()})
            df = pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
            df.insert(0, "start", np.arange(B))
            df.insert(0, "judge", jname)
            df.insert(0, "policy", pname)
            rows.append(df)
        print(f"[decompose] judge {jname} done")
        del state
        torch.cuda.empty_cache() if device.type == "cuda" else None
    out = pd.concat(rows, ignore_index=True)
    res = utils.results_dir("E4")
    out.to_parquet(res / "return_components.parquet", index=False)

    pens = [c for c in out.columns if c.startswith("pen_")]
    resid = (out["return"] + out[pens].sum(1)).abs().max()
    print(f"max |return - (-sum of terms)| = {resid:.2e}")
    saved = res / "returns.parquet"
    if saved.exists():
        m = out.merge(pd.read_parquet(saved)[["policy", "judge", "start", "return"]], on=["policy", "judge", "start"],
                      suffixes=("", "_saved"))
        print(f"rows matched to returns.parquet: {len(m)} / {len(out)}; "
              f"max |return - saved| = {(m['return'] - m['return_saved']).abs().max():.2e}")
    fam = out["policy"].str.replace(r"_s\d$", "", regex=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for col in pens + ["frac_bis_lt40", "frac_bis_gt60", "frac_map_lt65", "mean_abs_dbis", "mean_abs_dact"]:
        print(f"== {col}")
        print(out.assign(fam=fam).pivot_table(index="fam", columns="judge", values=col, aggfunc="mean")[
            list(judges)].round(3))


if __name__ == "__main__":
    main()
