"""One plotting style for every figure; model colours are fixed by family across experiments."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import utils  # noqa: E402

FAMILY_COLORS = {
    "pkpd": "#17BECF",
    "gru": "#4C72B0",
    "transformer": "#8172B3",
    "rssm": "#DD8452",
    "ensemble": "#C44E52",
    "hybrid": "#55A868",
    "bc": "#937860",
    "cql": "#DA8BC3",
    "clinician": "#8C8C8C",
}
FAMILY_ORDER = ["pkpd", "gru", "transformer", "rssm", "ensemble", "hybrid", "bc", "cql"]


def family_of(name: str) -> str:
    n = name.replace("policy_", "").replace("_quick", "")
    if n.startswith("rssm_ensemble"):
        return "ensemble"
    for fam in ["hybrid", "transformer", "rssm", "gru", "pkpd", "bc", "cql"]:
        if n.startswith(fam):
            return fam
    return "clinician"


def color(name: str) -> str:
    return FAMILY_COLORS.get(family_of(name), "#999999")


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "legend.frameon": False, "figure.constrained_layout.use": True,
    })


def save(fig, experiment: str, name: str):
    d = utils.figures_dir(experiment)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", bbox_inches="tight")
    return d / f"{name}.png"


def errorbar_plot(ax, df, x: str, y: str, lo: str, hi: str, group: str, xticks=None):
    groups = list(dict.fromkeys(df[group]))
    width = 0.8 / max(1, len(groups))
    xs = list(dict.fromkeys(df[x])) if xticks is None else xticks
    for gi, g in enumerate(groups):
        d = df[df[group] == g].set_index(x).reindex(xs)
        pos = np.arange(len(xs)) + (gi - (len(groups) - 1) / 2) * width
        ax.errorbar(pos, d[y], yerr=[d[y] - d[lo], d[hi] - d[y]], fmt="o", capsize=3, color=color(str(g)),
                    label=str(g))
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels([str(v) for v in xs])
    return ax


def heatmap(ax, matrix, fmt="{:.1f}", cmap="viridis"):
    im = ax.imshow(matrix.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(matrix.shape[0]))
    ax.set_yticklabels(matrix.index)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7, color="w")
    plt.colorbar(im, ax=ax)
    return ax


# ============================================================================ experiment figures

def base_name(name: str) -> str:
    return name.replace("_quick", "")


def error_vs_horizon(ci, signal: str, metric_label: str = "RMSE"):
    """ci: columns model, horizon_min, signal, estimate, lo, hi."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    d = ci[ci["signal"] == signal]
    for m, g in d.groupby("model"):
        g = g.sort_values("horizon_min")
        ax.plot(g["horizon_min"], g["estimate"], "o-", color=color(m), label=base_name(m))
        ax.fill_between(g["horizon_min"], g["lo"], g["hi"], color=color(m), alpha=0.15)
    ax.set_xlabel("horizon (min)")
    ax.set_ylabel(f"{signal.upper()} {metric_label}")
    ax.set_xticks([1, 5, 15])
    ax.legend(fontsize=8)
    return fig


def coverage_bars(summary):
    """summary: model, horizon_min, signal, coverage90."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, sig in zip(axes, ["bis", "map"]):
        d = summary[summary["signal"] == sig].groupby(["model", "horizon_min"])["coverage90"].mean().unstack()
        x = np.arange(len(d.columns))
        w = 0.8 / max(1, len(d))
        for i, (m, row) in enumerate(d.iterrows()):
            ax.bar(x + (i - (len(d) - 1) / 2) * w, row.values, w, color=color(m), label=base_name(m))
        ax.axhline(0.9, color="k", lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h} min" for h in d.columns])
        ax.set_title(f"{sig.upper()} 90% interval coverage")
    axes[0].legend(fontsize=7)
    return fig


def example_rollouts(batch, preds: dict, idx: list, history: int):
    """preds: model -> [S,B,H,3] numpy. BIS and MAP with clinician propofol doses for anchors idx."""
    fig, axes = plt.subplots(2, len(idx), figsize=(4.2 * len(idx), 5.5), squeeze=False)
    obs, mask = batch["obs"].cpu().numpy(), batch["mask"].cpu().numpy()
    fobs, fmask = batch["f_obs"].cpu().numpy(), batch["f_mask"].cpu().numpy()
    act, fact = batch["act"].cpu().numpy(), batch["f_act"].cpu().numpy()
    H = fobs.shape[1]
    th, tf = np.arange(-history + 1, 1) / 6, np.arange(1, H + 1) / 6
    for j, b in enumerate(idx):
        for r, (sig, k) in enumerate([("BIS", 0), ("MAP", 1)]):
            ax = axes[r, j]
            ax.plot(th, np.where(mask[b, :, k] > 0, obs[b, :, k], np.nan), color="k", lw=1)
            ax.plot(tf, np.where(fmask[b, :, k] > 0, fobs[b, :, k], np.nan), color="k", lw=1, ls=":")
            for m, y in preds.items():
                lo, hi = np.quantile(y[:, b, :, k], [0.05, 0.95], axis=0)
                ax.plot(tf, y[:, b, :, k].mean(0), color=color(m), label=base_name(m))
                ax.fill_between(tf, lo, hi, color=color(m), alpha=0.12)
            ax.set_ylabel(sig)
            if r == 0:
                tw = ax.twinx()
                tw.step(np.concatenate([th, tf]), np.concatenate([act[b, :, 0], fact[b, :, 0]]), color="#999", lw=0.8)
                tw.set_ylabel("propofol mg/kg/h", fontsize=7)
                tw.grid(False)
        axes[1, j].set_xlabel("min from anchor")
    axes[0, 0].legend(fontsize=7)
    return fig


def svr_by_arm(sign):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, drug in zip(axes, ["propofol", "remifentanil"]):
        d = sign[sign["drug"] == drug].groupby(["arm", "model"])["viol"].mean().unstack()
        x = np.arange(len(d))
        w = 0.8 / max(1, d.shape[1])
        for i, m in enumerate(d.columns):
            ax.bar(x + (i - (d.shape[1] - 1) / 2) * w, d[m].values, w, color=color(m), label=base_name(m))
        ax.set_xticks(x)
        ax.set_xticklabels(d.index)
        ax.set_title(f"{drug}: sign-violation rate")
    axes[0].legend(fontsize=7)
    return fig


def ladder_curves(responses, arms_cfg):
    lad = arms_cfg["ladder"]
    d = responses[responses["step"] == arms_cfg["eval_step"]]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m, g in d.groupby("model"):
        means = g.groupby("arm")["d_bis"].mean()
        ys = [0.0 if a == "baseline" else means.get(a, np.nan) for a in lad["arms"]]
        ax.plot(lad["multipliers"], ys, "o-", color=color(m), label=base_name(m))
    ax.set_xlabel("propofol multiplier")
    ax.set_ylabel("change in BIS at 5 min")
    ax.legend(fontsize=7)
    return fig


def bolus_time_course(responses, arm: str):
    d = responses[responses["arm"] == arm]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m, g in d.groupby("model"):
        mean = g.groupby("step")["d_bis"].mean()
        ax.plot(mean.index / 6, mean.values, color=color(m), label=base_name(m))
    ax.set_xlabel("min after bolus")
    ax.set_ylabel("change in BIS")
    ax.legend(fontsize=7)
    return fig


def _ratios(d):
    v = np.concatenate([d["mag_bis"].to_numpy(dtype=float), d["mag_map"].to_numpy(dtype=float)])
    return v[np.isfinite(v)]


def magnitude_boxes(sign):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    models = sorted(sign["model"].unique())
    data = [_ratios(sign[sign["model"] == m]) for m in models]
    bp = ax.boxplot([d if len(d) else [np.nan] for d in data], showfliers=False, patch_artist=True)
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(color(m))
    ax.set_xticks(range(1, len(models) + 1))
    ax.set_xticklabels([base_name(m) for m in models], rotation=30, ha="right")
    ax.axhline(1.0, color="k", lw=0.8)
    for y in (0.25, 4.0):
        ax.axhline(y, color="k", lw=0.6, ls=":")
    ax.set_yscale("symlog", linthresh=0.25)
    ax.set_ylabel("model / reference response at 5 min")
    return fig


def event_averages(eta_ci, signals=("map", "bis", "remi_ugkgmin")):
    """eta_ci: direction, signal, t_min, estimate, lo, hi."""
    dirs = list(dict.fromkeys(eta_ci["direction"]))
    fig, axes = plt.subplots(len(signals), 1, figsize=(6, 2.4 * len(signals)), sharex=True, squeeze=False)
    cols = {"increase": "#C44E52", "decrease": "#4C72B0", "incision": "#55A868"}
    for ax, sig in zip(axes[:, 0], signals):
        for dname in dirs:
            g = eta_ci[(eta_ci["signal"] == sig) & (eta_ci["direction"] == dname)].sort_values("t_min")
            ax.plot(g["t_min"], g["estimate"], color=cols.get(dname, "#555"), label=dname)
            ax.fill_between(g["t_min"], g["lo"], g["hi"], color=cols.get(dname, "#555"), alpha=0.15)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_ylabel(sig)
    axes[0, 0].legend(fontsize=8)
    axes[-1, 0].set_xlabel("min from event")
    return fig


def coefficient_plot(tidy, terms=("d_prop", "d_remi")):
    """tidy: outcome, term, coef, lo, hi."""
    d = tidy[tidy["term"].isin(terms)]
    fig, ax = plt.subplots(figsize=(5, 2.8))
    y = np.arange(len(d))
    ax.errorbar(d["coef"], y, xerr=[d["coef"] - d["lo"], d["hi"] - d["coef"]], fmt="o", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.outcome}: {r.term}" for r in d.itertuples()])
    ax.set_xlabel("coefficient (clustered 95% CI)")
    return fig


def stratified_svr(ci):
    """ci: model, stratum, drug, estimate, lo, hi."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, drug in zip(axes, ["propofol", "remifentanil"]):
        errorbar_plot(ax, ci[ci["drug"] == drug], "stratum", "estimate", "lo", "hi", "model")
        ax.set_title(f"{drug}: SVR by stratum")
    axes[0].legend(fontsize=7)
    return fig


def gap_plot(gaps, x="policy"):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    d = gaps.reset_index(drop=True)
    xs = np.arange(len(d))
    ax.errorbar(xs, d["estimate"], yerr=[d["estimate"] - d["lo"], d["hi"] - d["estimate"]], fmt="none", ecolor="#555")
    ax.scatter(xs, d["estimate"], c=[color(p) for p in d[x]])
    ax.set_xticks(xs)
    ax.set_xticklabels([base_name(p) for p in d[x]], rotation=40, ha="right", fontsize=7)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("normalized exploitation gap")
    return fig


def h1a_scatter(points):
    fig, ax = plt.subplots(figsize=(5, 4))
    for m, g in points.groupby("model"):
        ax.scatter(g["rmse_bis_5min"], g["svr"], color=color(m), label=base_name(m))
    ax.set_xlabel("E1 5-min BIS RMSE")
    ax.set_ylabel("E2 sign-violation rate")
    ax.legend(fontsize=7)
    return fig
