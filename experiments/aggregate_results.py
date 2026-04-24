"""
experiments.aggregate_results
==============================
Reads every ./results/ablations/*.json produced by run_ablations.py and
emits two publication-ready LaTeX tables:

    results/tables/ablation_table.tex         # ablation × dataset,  mean ± std
    results/tables/sota_comparison.tex        # full model vs. baselines

Also prints a markdown summary for fast paper drafting.

Usage
-----
    python experiments/aggregate_results.py
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


# Literature baselines for FD002 / FD004  (pick what you'll cite)
SOTA_FD002 = {
    "LSTM (Zheng 2017)":        {"rmse": 24.49, "nasa": 4450.0},
    "DCNN (Li 2018)":            {"rmse": 22.36, "nasa": 10412.0},
    "BiLSTM+Attn (Song 2020)":   {"rmse": 18.23, "nasa": 3295.0},
    "Transformer (Mo 2022)":     {"rmse": 15.71, "nasa": 1927.0},
    "STAR (Fan 2024)":           {"rmse": 14.72, "nasa": 1325.0},
}
SOTA_FD004 = {
    "LSTM (Zheng 2017)":        {"rmse": 28.17, "nasa": 5550.0},
    "DCNN (Li 2018)":            {"rmse": 23.31, "nasa": 12466.0},
    "BiLSTM+Attn (Song 2020)":   {"rmse": 21.26, "nasa": 3554.0},
    "Transformer (Mo 2022)":     {"rmse": 18.36, "nasa": 2614.0},
    "STAR (Fan 2024)":           {"rmse": 16.13, "nasa": 1852.0},
}


def load_all(folder: Path):
    records = []
    for f in folder.glob("*.json"):
        with open(f) as fp:
            records.append(json.load(fp))
    return records


def aggregate(records):
    """{(dataset, ablation) : {rmse: [...], nasa: [...], mae: [...]}}"""
    buckets = defaultdict(lambda: {"rmse": [], "nasa": [], "mae": []})
    for r in records:
        if "error" in r.get("result", {}):
            continue
        key = (r["dataset"], r["ablation"])
        res = r["result"]
        t   = res.get("test", res)
        if "rmse" in t:
            buckets[key]["rmse"].append(t["rmse"])
            buckets[key]["nasa"].append(t.get("nasa", t.get("nasa_score", 0.0)))
            buckets[key]["mae"].append(t.get("mae", 0.0))
    return buckets


def fmt(mu, sd):
    return f"{mu:.2f} $\\pm$ {sd:.2f}"


def ablation_table(buckets, out_path: Path):
    datasets  = sorted({k[0] for k in buckets})
    ablations = ["full", "no_physics", "no_moe_reg", "no_routing_sup", "single_expert"]
    rows = []
    rows.append(r"\begin{table}[t]\centering")
    rows.append(r"\caption{Ablation study on C-MAPSS FD002 and FD004 (mean $\pm$ std over 5 seeds).}")
    rows.append(r"\label{tab:ablation}")
    rows.append(r"\begin{tabular}{l" + "cc" * len(datasets) + r"}\hline")
    header = "Variant"
    for d in datasets:
        header += f" & \\multicolumn{{2}}{{c}}{{{d}}}"
    rows.append(header + r"\\")
    rows.append(" & " + " & ".join(["RMSE", "NASA"] * len(datasets)) + r"\\\hline")

    for abl in ablations:
        line = abl.replace("_", r"\_")
        for d in datasets:
            vals = buckets.get((d, abl), {"rmse": [], "nasa": []})
            if vals["rmse"]:
                r_mu, r_sd = np.mean(vals["rmse"]), np.std(vals["rmse"])
                n_mu, n_sd = np.mean(vals["nasa"]), np.std(vals["nasa"])
                line += f" & {fmt(r_mu, r_sd)} & {fmt(n_mu, n_sd)}"
            else:
                line += " & -- & --"
        rows.append(line + r"\\")
    rows.append(r"\hline\end{tabular}\end{table}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(rows))
    print(f"  → {out_path}")


def sota_table(buckets, out_path: Path):
    rows = []
    rows.append(r"\begin{table}[t]\centering")
    rows.append(r"\caption{Comparison with state-of-the-art on FD002 and FD004.}")
    rows.append(r"\label{tab:sota}")
    rows.append(r"\begin{tabular}{lcccc}\hline")
    rows.append(r"Method & FD002 RMSE & FD002 NASA & FD004 RMSE & FD004 NASA \\\hline")

    for name, m2 in SOTA_FD002.items():
        m4 = SOTA_FD004.get(name, {"rmse": 0.0, "nasa": 0.0})
        rows.append(f"{name} & {m2['rmse']:.2f} & {m2['nasa']:.1f} "
                    f"& {m4['rmse']:.2f} & {m4['nasa']:.1f} \\\\")
    # Ours
    m2 = buckets.get(("FD002", "full"), {"rmse": [], "nasa": []})
    m4 = buckets.get(("FD004", "full"), {"rmse": [], "nasa": []})
    line = r"\textbf{PIRAVS-Net (ours)}"
    for vals in (m2, m4):
        if vals["rmse"]:
            line += f" & \\textbf{{{np.mean(vals['rmse']):.2f}}}"
            line += f" & \\textbf{{{np.mean(vals['nasa']):.1f}}}"
        else:
            line += " & -- & --"
    rows.append(line + r"\\")
    rows.append(r"\hline\end{tabular}\end{table}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(rows))
    print(f"  → {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir",  default="./results/ablations")
    p.add_argument("--out_dir", default="./results/tables")
    args = p.parse_args()

    recs = load_all(Path(args.in_dir))
    if not recs:
        print("No records found. Run run_ablations.py first.")
        return
    print(f"Loaded {len(recs)} records.")
    b = aggregate(recs)

    ablation_table(b, Path(args.out_dir) / "ablation_table.tex")
    sota_table(b,     Path(args.out_dir) / "sota_comparison.tex")

    # Markdown preview
    print("\n=== Markdown preview ===")
    print(f"{'dataset':8s}  {'ablation':18s}  {'n':>2s}  {'RMSE':>13s}  {'NASA':>16s}")
    for (d, a), v in sorted(b.items()):
        if v["rmse"]:
            mu_r, sd_r = np.mean(v["rmse"]), np.std(v["rmse"])
            mu_n, sd_n = np.mean(v["nasa"]), np.std(v["nasa"])
            print(f"{d:8s}  {a:18s}  {len(v['rmse']):>2d}  "
                  f"{mu_r:>6.2f}±{sd_r:<5.2f}  {mu_n:>7.1f}±{sd_n:<7.1f}")


if __name__ == "__main__":
    main()
