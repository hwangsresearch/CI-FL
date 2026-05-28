#!/usr/bin/env python
"""Regenerate E1 heatmaps (hit rate & AUROC) from an existing results CSV."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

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

    for metric, label, fname in [
        ("steady_state_hit_rate", "steady-state hit rate", "e1_hit_rate_heatmap.png"),
        ("final_AUROC", "final AUROC", "e1_auroc_heatmap.png"),
    ]:
        pivot = df.groupby(["N", "K"])[metric].mean().reset_index()
        N_vals = sorted(pivot["N"].unique())
        K_vals = sorted(pivot["K"].unique())
        matrix = np.full((len(N_vals), len(K_vals)), np.nan)
        for _, row in pivot.iterrows():
            i = N_vals.index(int(row["N"]))
            j = K_vals.index(int(row["K"]))
            matrix[i, j] = row[metric]

        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(matrix, cmap="viridis" if "hit" in metric.lower() else "RdYlGn", aspect="auto")
        ax.set_xticks(range(len(K_vals)))
        ax.set_xticklabels(K_vals)
        ax.set_yticks(range(len(N_vals)))
        ax.set_yticklabels(N_vals)
        ax.set_xlabel("Cache slots K")
        ax.set_ylabel("Clients N")
        ax.set_title(label)
        for i in range(len(N_vals)):
            for j in range(len(K_vals)):
                if not np.isnan(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center", fontsize=11, fontweight="bold",
                            color="white" if matrix[i, j] < (matrix[~np.isnan(matrix)].mean()) else "black")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(fig_dir / fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {fig_dir / fname}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(root / "results" / "e1_transformer.csv"))
    parser.add_argument("--fig_dir", default=str(root / "figures"))
    args = parser.parse_args()
    plot_results(Path(args.csv), Path(args.fig_dir))
