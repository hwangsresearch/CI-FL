#!/usr/bin/env python

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def plot_results(csv_path: Path, fig_dir: Path, steady_window: int = 20):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"{csv_path} is empty")
        return

    fig_dir.mkdir(parents=True, exist_ok=True)

    seeds = sorted(df["seed"].unique())
    max_round = int(df["round"].max())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))   # ← (1) 3→2 panel, figsize 도 줄임

    # --- Panel 1: hit rate -----------------------------------------------
    ax = axes[0]
    for seed in seeds:
        sub = df[df["seed"] == seed].sort_values("round")
        ax.plot(sub["round"], sub["hit_rate_t"], linewidth=1.0, label=f"seed {seed}")
    mean_hr = df.groupby("round")["hit_rate_t"].mean()
    ax.plot(mean_hr.index, mean_hr.values, color="black", linewidth=2.0, label="mean")

    steady = df[df["round"] > max_round - steady_window]["hit_rate_t"]
    hstar, hstar_std = float(steady.mean()), float(steady.std())
    ax.axhline(hstar, color="black", linestyle="--", linewidth=1.0)
    ax.axhspan(hstar - hstar_std, hstar + hstar_std, color="gray", alpha=0.15)
    ax.text(0.02, 0.05,
            f"$h^*={hstar:.3f}\\pm{hstar_std:.3f}$",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))

    ax.set_xlabel("Round")
    ax.set_ylabel("Hit rate")
    ax.set_title("Cache hit rate")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8, loc="lower right")

    # ← (2) AUROC panel 블록 통째로 삭제 (axes[1] = AUROC 부분)

    # --- Panel 2: cumulative slot drift ----------------------------------
    ax = axes[1]
    drift_col = "mean_cumulative_slot_drift_t"
    if drift_col in df.columns:
        for seed in seeds:
            sub = df[df["seed"] == seed].sort_values("round")
            ax.plot(sub["round"], sub[drift_col], linewidth=1.0, label=f"seed {seed}")
        finals = df[df["round"] == max_round].set_index("seed")[drift_col]
        d_min, d_max = float(finals.min()), float(finals.max())
        ax.text(0.02, 0.92,
                f"final: {d_min:.3f}-{d_max:.3f}",
                transform=ax.transAxes, fontsize=10,
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
        ax.set_xlabel("Round")
        ax.set_ylabel("Cumulative drift (1 - cos)")
        ax.set_title("Cache slot drift")
        ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    out = fig_dir / "saturation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}  [h*={hstar:.3f}+/-{hstar_std:.3f}, "
          f"drift {d_min:.3f}-{d_max:.3f}]")
          
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(root / "results" / "saturation_transformer.csv"))
    parser.add_argument("--fig_dir", default=str(root / "figures"))
    parser.add_argument("--steady_window", type=int, default=20,
                        help="Number of trailing rounds used for the steady-state h* statistic")
    args = parser.parse_args()
    plot_results(Path(args.csv), Path(args.fig_dir), args.steady_window)
