"""
experiments.paper_figures
==========================
Publication-quality figures for the PIRAVS-Net manuscript.

Generates (from the outputs of the other experiment scripts):
    fig1_architecture.png           (hand-drawn in TikZ; placeholder here)
    fig2_expert_regime_conf.pdf     — from expert_analysis_tensors.npz
    fig3_vhat_trajectories.pdf      — from expert_analysis_tensors.npz
    fig4_uncertainty_scatter.pdf    — from uncertainty_samples.npz
    fig5_reliability_diagram.pdf    — from uncertainty_samples.npz
    fig6_sensor_dropout.pdf         — from sensor_dropout.json
    fig7_ablation_bars.pdf          — from aggregated results

All figures use a consistent style suitable for Elsevier single-column layout
(width ≈ 3.5 in) and all-seriff fonts.

Usage
-----
    python experiments/paper_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Elsevier-friendly defaults
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":         9,
    "axes.labelsize":    9,
    "axes.titlesize":    10,
    "legend.fontsize":   8,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
})

OUT = Path("./results/figures")
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Fig 2 : expert-regime confusion heatmap
# ---------------------------------------------------------------------------
def fig_confusion(path="./results/expert_analysis_tensors.npz"):
    if not Path(path).exists():
        print(f"[skip] {path} not found")
        return
    conf = np.load(path)["confusion"]
    K = conf.shape[0]

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    im = ax.imshow(conf, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            c = "white" if conf[i, j] > 0.5 else "black"
            ax.text(j, i, f"{conf[i,j]:.2f}", ha="center", va="center",
                    color=c, fontsize=7)
    ax.set_xlabel("Expert index"); ax.set_ylabel("K-Means regime")
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_title("Expert–regime routing confusion")
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.savefig(OUT / "fig2_expert_regime_conf.pdf")
    plt.close(fig)
    print("  ✓ fig2_expert_regime_conf.pdf")


# ---------------------------------------------------------------------------
# Fig 3 : virtual-sensor trajectories on 4 random engines
# ---------------------------------------------------------------------------
def fig_vhat_trajectories(path="./results/expert_analysis_tensors.npz", n_engines=4):
    if not Path(path).exists():
        print(f"[skip] {path} not found")
        return
    d = np.load(path)
    V = d["vhats"]
    idx = np.linspace(0, V.shape[0] - 1, n_engines).astype(int)

    S_v = V.shape[-1]
    fig, axes = plt.subplots(n_engines, 1, figsize=(3.5, 1.3 * n_engines),
                             sharex=True)
    for ax, i in zip(axes, idx):
        for j in range(S_v):
            ax.plot(V[i, :, j], label=f"$\\hat v_{j}$", lw=1)
        ax.set_ylabel(f"engine {i}", fontsize=8)
    axes[-1].set_xlabel("time step")
    axes[0].legend(loc="upper right", ncol=S_v, fontsize=7, frameon=False)
    axes[0].set_title("Virtual-sensor trajectories")
    fig.savefig(OUT / "fig3_vhat_trajectories.pdf")
    plt.close(fig)
    print("  ✓ fig3_vhat_trajectories.pdf")


# ---------------------------------------------------------------------------
# Fig 4 : uncertainty scatter  (pred vs. true with 95 % band)
# ---------------------------------------------------------------------------
def fig_uncertainty(path="./results/uncertainty_samples.npz"):
    if not Path(path).exists():
        print(f"[skip] {path} not found")
        return
    d = np.load(path)
    samples, y = d["samples"], d["targets"]
    mean = samples.mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=1)

    order = np.argsort(y)
    y_s, m_s = y[order], mean[order]
    l_s, h_s = lo[order], hi[order]

    fig, ax = plt.subplots(figsize=(3.5, 3))
    ax.fill_between(np.arange(len(y)), l_s, h_s, alpha=0.25,
                    label="95% CI", color="C0")
    ax.plot(m_s, lw=1, color="C0", label="Predicted (MC mean)")
    ax.plot(y_s, lw=1, color="k", ls="--", label="True RUL")
    ax.set_xlabel("Test engine (sorted by true RUL)")
    ax.set_ylabel("RUL (cycles)")
    ax.legend(frameon=False)
    ax.set_title("Predictive uncertainty (MC-Dropout)")
    fig.savefig(OUT / "fig4_uncertainty_scatter.pdf")
    plt.close(fig)
    print("  ✓ fig4_uncertainty_scatter.pdf")


# ---------------------------------------------------------------------------
# Fig 5 : reliability diagram (predicted std vs. empirical error)
# ---------------------------------------------------------------------------
def fig_reliability(path="./results/uncertainty_samples.npz"):
    if not Path(path).exists():
        print(f"[skip] {path} not found")
        return
    d = np.load(path)
    samples, y = d["samples"], d["targets"]
    mean = samples.mean(axis=1); std = samples.std(axis=1)
    err  = np.abs(mean - y)

    order  = np.argsort(std)
    chunks = np.array_split(order, 10)
    x_bin  = [std[c].mean() for c in chunks]
    y_bin  = [err[c].mean() for c in chunks]

    fig, ax = plt.subplots(figsize=(3.3, 3.3))
    lim = max(max(x_bin), max(y_bin))
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="Ideal")
    ax.plot(x_bin, y_bin, "o-", lw=1.2, color="C3", label="Empirical")
    ax.set_xlabel("Predicted std (cycles)")
    ax.set_ylabel("Mean absolute error (cycles)")
    ax.set_title("Reliability diagram")
    ax.legend(frameon=False)
    fig.savefig(OUT / "fig5_reliability_diagram.pdf")
    plt.close(fig)
    print("  ✓ fig5_reliability_diagram.pdf")


# ---------------------------------------------------------------------------
# Fig 6 : sensor-dropout robustness
# ---------------------------------------------------------------------------
def fig_sensor_dropout(path="./results/sensor_dropout.json"):
    if not Path(path).exists():
        print(f"[skip] {path} not found")
        return
    with open(path) as f:
        d = json.load(f)
    sensors = sorted(d["per_sensor"].keys(), key=lambda s: int(s[1:]))
    modes = ["zero", "noise", "stuck"]
    vals = {m: [d["per_sensor"][s][m]["pct_degradation"] for s in sensors]
            for m in modes}

    x = np.arange(len(sensors)); w = 0.25
    fig, ax = plt.subplots(figsize=(6.8, 3))
    for i, m in enumerate(modes):
        ax.bar(x + (i - 1) * w, vals[m], w, label=m)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(sensors, rotation=60, fontsize=7)
    ax.set_ylabel("RMSE degradation (%)")
    ax.set_title("Per-sensor corruption robustness")
    ax.legend(frameon=False, ncol=3)
    fig.savefig(OUT / "fig6_sensor_dropout.pdf")
    plt.close(fig)
    print("  ✓ fig6_sensor_dropout.pdf")


# ---------------------------------------------------------------------------
# Fig 7 : ablation bars
# ---------------------------------------------------------------------------
def fig_ablation_bars(in_dir="./results/ablations"):
    recs = [json.loads(Path(p).read_text()) for p in Path(in_dir).glob("*.json")]
    if not recs:
        print(f"[skip] {in_dir} empty")
        return
    abls = ["full", "no_physics", "no_moe_reg", "no_routing_sup", "single_expert"]
    dsets = sorted({r["dataset"] for r in recs})

    fig, ax = plt.subplots(figsize=(5.5, 3))
    w = 0.35
    x = np.arange(len(abls))
    for i, ds in enumerate(dsets):
        mu, sd = [], []
        for a in abls:
            vs = [r["result"]["test"]["rmse"]
                  for r in recs
                  if r["dataset"] == ds and r["ablation"] == a
                  and "error" not in r.get("result", {})
                  and "test" in r.get("result", {})]
            mu.append(np.mean(vs) if vs else 0)
            sd.append(np.std(vs) if vs else 0)
        ax.bar(x + (i - 0.5) * w, mu, w, yerr=sd, label=ds, capsize=2)
    ax.set_xticks(x); ax.set_xticklabels(abls, rotation=30, ha="right")
    ax.set_ylabel("Test RMSE")
    ax.set_title("Ablation results (mean ± std, 5 seeds)")
    ax.legend(frameon=False)
    fig.savefig(OUT / "fig7_ablation_bars.pdf")
    plt.close(fig)
    print("  ✓ fig7_ablation_bars.pdf")


if __name__ == "__main__":
    print("Generating paper figures...")
    fig_confusion()
    fig_vhat_trajectories()
    fig_uncertainty()
    fig_reliability()
    fig_sensor_dropout()
    fig_ablation_bars()
    print(f"\nAll figures → {OUT.resolve()}")
