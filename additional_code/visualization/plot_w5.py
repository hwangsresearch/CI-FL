#!/usr/bin/env python
"""Regenerate W5 figure (hit rate & AUROC vs Dirichlet alpha) from an existing CSV."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def plot_results(csv_path: Path, fig_dir: Path):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"{csv_path} is empty")
        return

    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cifl = df[df["method"] == "CI-FL"]
    if not cifl.empty:
        grouped = cifl.groupby("alpha_dir")["hit_rate"]
        alphas = sorted(cifl["alpha_dir"].unique())
        means = [grouped.get_group(a).mean() for a in alphas]
        stds = [grouped.get_group(a).std() for a in alphas]
        ax = axes[0]
        ax.errorbar(alphas, means, yerr=stds, marker="o", capsize=5, linewidth=1.5)
        ax.set_xlabel("Dirichlet alpha")
        ax.set_ylabel("Hit rate")
        ax.set_title("CI-FL hit rate vs non-IID")
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)

    ax = axes[1]
    for method, color, marker in [("CI-FL", "tab:blue", "o"), ("FedAvg", "tab:orange", "s")]:
        sub = df[df["method"] == method]
        if sub.empty:
            continue
        grouped = sub.groupby("alpha_dir")["AUROC"]
        alphas = sorted(sub["alpha_dir"].unique())
        means = [grouped.get_group(a).mean() for a in alphas]
        stds = [grouped.get_group(a).std() for a in alphas]
        ax.errorbar(alphas, means, yerr=stds, marker=marker, capsize=5, linewidth=1.5, label=method, color=color)
    ax.set_xlabel("Dirichlet alpha")
    ax.set_ylabel("AUROC")
    ax.set_title("AUROC vs non-IID")
    ax.set_xscale("log")
    ax.legend()

    plt.tight_layout()
    out = fig_dir / "w5.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(root / "results" / "w5_transformer.csv"))
    parser.add_argument("--fig_dir", default=str(root / "figures"))
    args = parser.parse_args()
    plot_results(Path(args.csv), Path(args.fig_dir))
