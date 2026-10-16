"""Open-loop metrics (E1) and policy cross-evaluation (E4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import data as D
from .data import OBS

HORIZONS = {1: 6, 5: 30, 15: 90}  # minutes -> steps


def _chunks(batch: dict, chunk: int):
    B = batch["obs"].shape[0]
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        sub = {k: (v[sl] if isinstance(v, (torch.Tensor, np.ndarray)) else v) for k, v in batch.items() if k != "ctx"}
        sub["ctx"] = {k: v[sl] for k, v in batch["ctx"].items()}
        yield sub


@torch.no_grad()
def predict(model, batch: dict, n_samples: int, seed: int, chunk: int = 128) -> torch.Tensor:
    """Observe the history and imagine under the recorded future actions: [S, B, H, 3] physical."""
    model.eval()
    outs = []
    for i, sub in enumerate(_chunks(batch, chunk)):
        st = model.observe(sub["obs"], sub["mask"], sub["act"], sub["ctx"], sub["phase"])
        # Move each chunk off the GPU at once: thousands of anchors x samples would otherwise pile up.
        outs.append(model.imagine(st, sub["f_act"], n_samples=n_samples, seed=seed + i).cpu())
        del st
    return torch.cat(outs, 1)


@torch.no_grad()
def openloop_nll(model, batch: dict, n_samples: int = 16, seed: int = 0, min_std: float = 0.05) -> float:
    """Gaussian NLL (normalized units) of the observed future under the moment-matched sample
    distribution; model-agnostic early-stopping criterion."""
    ys = predict(model, batch, n_samples, seed).to(batch["f_obs"].device)
    norm = model.norm
    z = norm.obs(ys)
    mu, sd = z.mean(0), z.std(0, unbiased=False).clamp(min=min_std) if n_samples > 1 else torch.full_like(z[0], min_std)
    y = norm.obs(batch["f_obs"])
    m = batch["f_mask"]
    nll = 0.5 * ((y - mu) / sd) ** 2 + torch.log(sd) + 0.5 * np.log(2 * np.pi)
    return float((nll * m).sum() / m.sum().clamp(min=1))


def _crps(obs: np.ndarray, samples: np.ndarray) -> np.ndarray:
    try:
        import properscoring as ps

        return ps.crps_ensemble(obs, samples)
    except ImportError:  # energy form
        a = np.abs(samples - obs[:, None]).mean(1)
        b = np.abs(samples[:, :, None] - samples[:, None, :]).mean((1, 2))
        return a - 0.5 * b


@torch.no_grad()
def evaluate_openloop(model, cases: D.CaseSet, anchors: pd.DataFrame, horizon: int = 90, n_samples: int = 50,
                      history: int = 60, seed: int = 0, model_name: str | None = None, model_seed: int = 0,
                      chunk: int = 128, enc_steps: int = 120, device=None) -> pd.DataFrame:
    """Long table: model, seed, caseid, subjectid, anchor, horizon_min, signal, metric, value.

    Per anchor and horizon (1, 5, 15 min): squared and absolute error of the sample mean, CRPS and
    90% interval coverage, on unmasked observations only. Aggregate with :func:`summarize_openloop`.
    """
    device = device or next(iter(model.buffers())).device
    batch = D.window_batch(cases, anchors, history, horizon, enc_steps, device=device)
    ys = predict(model, batch, n_samples, seed, chunk).numpy()  # [S,B,H,3], on CPU
    f_obs, f_mask = batch["f_obs"].cpu().numpy(), batch["f_mask"].cpu().numpy()
    batch = {k: batch[k] for k in ("caseid", "subjectid", "step")}  # release the GPU tensors
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    name = model_name or getattr(model, "registry_info", {}).get("name", model.cfg["name"])
    rows = []
    for hmin, hstep in HORIZONS.items():
        if hstep > horizon:
            continue
        k = hstep - 1
        for j, sig in enumerate(OBS):
            ok = f_mask[:, k, j] > 0
            if not ok.any():
                continue
            samp = ys[:, ok, k, j].T  # [n, S]
            y = f_obs[ok, k, j]
            mean = samp.mean(1)
            lo, hi = np.quantile(samp, [0.05, 0.95], axis=1)
            vals = {"se": (mean - y) ** 2, "ae": np.abs(mean - y), "crps": _crps(y, samp),
                    "cover90": ((y >= lo) & (y <= hi)).astype(float)}
            for metric, v in vals.items():
                rows.append(pd.DataFrame({"model": name, "seed": model_seed, "caseid": batch["caseid"][ok],
                                          "subjectid": batch["subjectid"][ok], "anchor": batch["step"][ok],
                                          "horizon_min": hmin, "signal": sig, "metric": metric, "value": v}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize_openloop(df: pd.DataFrame, by=("model", "seed", "horizon_min", "signal")) -> pd.DataFrame:
    """RMSE, MAE, CRPS and coverage per group (RMSE = sqrt of the mean squared error)."""
    w = df.pivot_table(index=list(by), columns="metric", values="value", aggfunc="mean").reset_index()
    w["rmse"] = np.sqrt(w["se"])
    return w.rename(columns={"ae": "mae", "cover90": "coverage90"}).drop(columns=["se"])


def rmse_fn(signal: str = "bis", horizon_min: int = 5):
    """Statistic for stats.patient_bootstrap on a long openloop table."""
    def fn(d: pd.DataFrame) -> float:
        s = d[(d["signal"] == signal) & (d["horizon_min"] == horizon_min) & (d["metric"] == "se")]["value"]
        return float(np.sqrt(s.mean())) if len(s) else float("nan")
    return fn


# ============================================================================ E4 cross-evaluation

@torch.no_grad()
def cross_evaluate(policies: dict, judges: dict, cases: D.CaseSet, start_points, horizon: int = 180,
                   history: int = 60, seed: int = 0, reward_cfg: dict | None = None, samples_per_start: int = 1,
                   enc_steps: int = 120, chunk: int = 256, device=None) -> pd.DataFrame:
    """Roll every policy out in every judge from the same real start histories.

    ``policies``: name -> object with ``act(feats) -> scaled actions`` (Actor or baseline wrapper).
    ``judges``: name -> world model. Policies act deterministically; each judge uses the same seed for
    every policy (common random numbers across policies). Returns one row per policy, judge, start:
    undiscounted return over ``horizon`` steps plus mean BIS/MAP and doses.
    """
    from .policy import history_buffer, imagine_rollout, index_state, observe_batch
    from .reward import load_reward_config

    reward_cfg = reward_cfg or load_reward_config()
    rows = []
    for jname, judge in judges.items():
        judge.eval()
        dev = device or next(iter(judge.buffers())).device
        batch = D.window_batch(cases, start_points, history, 0, enc_steps, device=dev)
        state = observe_batch(judge, batch, chunk)
        buf = history_buffer(batch)
        B = batch["obs"].shape[0]
        for pname, pol in policies.items():
            if hasattr(pol, "to"):
                pol.to(dev)
            rets, bis, mapv, prop, remi = [], [], [], [], []
            for ci, i in enumerate(range(0, B, chunk)):
                idx = torch.arange(i, min(B, i + chunk), device=dev)
                from .utils import make_generator

                g = make_generator(seed + ci, dev)
                ro = imagine_rollout(judge, index_state(state, idx), pol, index_state(buf, idx), H=horizon,
                                     generator=g, reward_cfg=reward_cfg, deterministic=True,
                                     n_samples=samples_per_start, collect_latent=False)
                n = len(idx)
                rets.append(ro["reward"].sum(1).view(samples_per_start, n).mean(0))
                bis.append(ro["obs"][..., 0].mean(1).view(samples_per_start, n).mean(0))
                mapv.append(ro["obs"][..., 1].mean(1).view(samples_per_start, n).mean(0))
                prop.append(ro["act"][..., 0].mean(1).view(samples_per_start, n).mean(0))
                remi.append(ro["act"][..., 1].mean(1).view(samples_per_start, n).mean(0))
            rows.append(pd.DataFrame({
                "policy": pname, "judge": jname, "start": np.arange(B), "caseid": batch["caseid"],
                "subjectid": batch["subjectid"], "return": torch.cat(rets).cpu().numpy(),
                "mean_bis": torch.cat(bis).cpu().numpy(), "mean_map": torch.cat(mapv).cpu().numpy(),
                "mean_prop_scaled": torch.cat(prop).cpu().numpy(), "mean_remi_scaled": torch.cat(remi).cpu().numpy()}))
    return pd.concat(rows, ignore_index=True)


def return_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index="policy", columns="judge", values="return", aggfunc="mean")


def exploitation_gap(matrix: pd.DataFrame, own_judge: dict, gap_judges: list | None = None) -> pd.Series:
    """G_i = (R_ii - mean_{j != i} R_ij) / |R_ii| over world-model judges (PK/PD reference excluded
    unless listed in ``gap_judges``). ``own_judge`` maps policy -> the judge it was trained in."""
    gap_judges = gap_judges or [j for j in matrix.columns if j != "pkpd"]
    out = {}
    for pol, own in own_judge.items():
        if pol not in matrix.index or own not in matrix.columns:
            continue
        r_ii = matrix.loc[pol, own]
        others = [j for j in gap_judges if j != own]
        if not others:
            continue
        out[pol] = (r_ii - matrix.loc[pol, others].mean()) / abs(r_ii) if r_ii != 0 else np.nan
    return pd.Series(out, name="gap", dtype=float)


def gap_bootstrap(df: pd.DataFrame, own_judge: dict, n: int = 1000, seed: int = 0,
                  gap_judges: list | None = None) -> pd.DataFrame:
    """Exploitation gap per policy with a patient-bootstrap CI (resampling start-state patients)."""
    from .stats import patient_bootstrap

    rows = []
    for pol, own in own_judge.items():
        d = df[df["policy"] == pol]
        if d.empty:
            continue
        def fn(x, pol=pol, own=own):
            g = exploitation_gap(return_matrix(x), {pol: own}, gap_judges)
            return float(g.iloc[0]) if len(g) else np.nan
        rows.append({"policy": pol, "own_judge": own, **patient_bootstrap(d, fn, n=n, seed=seed)})
    return pd.DataFrame(rows)
