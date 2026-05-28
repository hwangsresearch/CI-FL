"""
Generate all plots including tau sensitivity, K sensitivity, scalability.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 14,
    "legend.fontsize": 10, "figure.dpi": 150,
})

SAVE_DIR = "results/figures"


def plot_tau_sensitivity():
    """AUROC vs Communication cost for different tau values."""
    # Mortality
    mort_tau = {
        0.01: {"auroc": 0.8108, "comm": 13.53},
        0.05: {"auroc": 0.8095, "comm": 10.03},
        0.10: {"auroc": 0.8070, "comm": 7.00},
        0.15: {"auroc": 0.8082, "comm": 3.84},
        0.20: {"auroc": 0.7993, "comm": 0.63},
    }
    # Sepsis
    sep_tau = {
        0.01: {"auroc": 0.8339, "comm": 13.94},
        0.05: {"auroc": 0.8339, "comm": 10.16},
        0.10: {"auroc": 0.8331, "comm": 7.72},
        0.15: {"auroc": 0.8353, "comm": 4.03},
        0.20: {"auroc": 0.8267, "comm": 0.84},
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Mortality
    taus = list(mort_tau.keys())
    aurocs = [mort_tau[t]["auroc"] for t in taus]
    comms = [mort_tau[t]["comm"] for t in taus]

    ax1.plot(comms, aurocs, "o-", color="#E63946", linewidth=2, markersize=10, zorder=5)
    for t, a, c in zip(taus, aurocs, comms):
        ax1.annotate(f"t={t}", (c, a), textcoords="offset points",
                     xytext=(0, 12), ha="center", fontsize=9)
    ax1.axhline(y=0.8161, color="#457B9D", linestyle="--", alpha=0.7, label="FedAvg (0.8161)")
    ax1.axhline(y=0.7996, color="#2A9D8F", linestyle="--", alpha=0.7, label="Local Only (0.7996)")
    ax1.set_xlabel("Communication Cost (MB)")
    ax1.set_ylabel("AUROC")
    ax1.set_title("Mortality - Performance vs Efficiency")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    # Sepsis
    taus = list(sep_tau.keys())
    aurocs = [sep_tau[t]["auroc"] for t in taus]
    comms = [sep_tau[t]["comm"] for t in taus]

    ax2.plot(comms, aurocs, "o-", color="#E63946", linewidth=2, markersize=10, zorder=5)
    for t, a, c in zip(taus, aurocs, comms):
        ax2.annotate(f"t={t}", (c, a), textcoords="offset points",
                     xytext=(0, 12), ha="center", fontsize=9)
    ax2.axhline(y=0.8342, color="#457B9D", linestyle="--", alpha=0.7, label="FedAvg (0.8342)")
    ax2.axhline(y=0.8270, color="#2A9D8F", linestyle="--", alpha=0.7, label="Local Only (0.8270)")
    ax2.set_xlabel("Communication Cost (MB)")
    ax2.set_ylabel("AUROC")
    ax2.set_title("Sepsis - Performance vs Efficiency")
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"{SAVE_DIR}/tau_sensitivity_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {SAVE_DIR}/tau_sensitivity_tradeoff.png")


def plot_tau_bar():
    """Bar chart: AUROC and Comm savings for each tau."""
    taus = ["0.01", "0.05", "0.10", "0.15", "0.20"]
    mort_auroc = [0.8108, 0.8095, 0.8070, 0.8082, 0.7993]
    mort_savings = [3.8, 28.7, 50.2, 72.7, 95.5]
    sep_auroc = [0.8339, 0.8339, 0.8331, 0.8353, 0.8267]
    sep_savings = [0.9, 27.8, 45.1, 71.3, 94.0]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

    # Mortality AUROC
    colors = ["#457B9D"] * 5
    colors[3] = "#E63946"  # highlight tau=0.15
    ax1.bar(taus, mort_auroc, color=colors, alpha=0.85)
    ax1.axhline(y=0.8161, color="gray", linestyle="--", alpha=0.5, label="FedAvg")
    ax1.set_ylabel("AUROC"); ax1.set_xlabel("tau"); ax1.set_title("Mortality - AUROC")
    ax1.legend(); ax1.grid(True, alpha=0.3, axis="y")

    # Mortality Savings
    ax2.bar(taus, mort_savings, color=colors, alpha=0.85)
    ax2.set_ylabel("Comm Savings (%)"); ax2.set_xlabel("tau"); ax2.set_title("Mortality - Savings")
    ax2.grid(True, alpha=0.3, axis="y")

    # Sepsis AUROC
    colors_s = ["#457B9D"] * 5
    colors_s[3] = "#E63946"
    ax3.bar(taus, sep_auroc, color=colors_s, alpha=0.85)
    ax3.axhline(y=0.8342, color="gray", linestyle="--", alpha=0.5, label="FedAvg")
    ax3.set_ylabel("AUROC"); ax3.set_xlabel("tau"); ax3.set_title("Sepsis - AUROC")
    ax3.legend(); ax3.grid(True, alpha=0.3, axis="y")

    # Sepsis Savings
    ax4.bar(taus, sep_savings, color=colors_s, alpha=0.85)
    ax4.set_ylabel("Comm Savings (%)"); ax4.set_xlabel("tau"); ax4.set_title("Sepsis - Savings")
    ax4.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(f"{SAVE_DIR}/tau_sensitivity_bars.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {SAVE_DIR}/tau_sensitivity_bars.png")


def plot_k_sensitivity():
    """K sensitivity bar chart."""
    ks = ["5", "10", "20", "50"]
    aurocs = [0.8076, 0.8067, 0.8070, 0.8091]
    comms = [8.44, 7.03, 7.00, 7.16]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(ks, aurocs, color="#457B9D", alpha=0.85)
    ax1.axhline(y=0.8161, color="gray", linestyle="--", alpha=0.5, label="FedAvg")
    ax1.set_xlabel("Cache Capacity (K)"); ax1.set_ylabel("AUROC")
    ax1.set_title("Cache Capacity vs AUROC (Mortality, tau=0.1)")
    ax1.legend(); ax1.grid(True, alpha=0.3, axis="y")
    ax1.set_ylim(0.80, 0.82)

    ax2.bar(ks, comms, color="#E63946", alpha=0.85)
    ax2.axhline(y=14.06, color="gray", linestyle="--", alpha=0.5, label="FedAvg")
    ax2.set_xlabel("Cache Capacity (K)"); ax2.set_ylabel("Communication (MB)")
    ax2.set_title("Cache Capacity vs Communication (Mortality, tau=0.1)")
    ax2.legend(); ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(f"{SAVE_DIR}/k_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {SAVE_DIR}/k_sensitivity.png")


def plot_scalability():
    """Scalability: CI-FL vs FedAvg at different N."""
    ns = [3, 6, 9]
    cifl = [0.7964, 0.7961, 0.8196]
    fedavg = [0.7867, 0.8444, 0.8155]

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(ns))
    w = 0.3
    ax.bar(x - w/2, cifl, w, label="CI-FL (Ours)", color="#E63946", alpha=0.85)
    ax.bar(x + w/2, fedavg, w, label="FedAvg", color="#457B9D", alpha=0.85)

    for i, (c, f) in enumerate(zip(cifl, fedavg)):
        ax.text(i - w/2, c + 0.003, f"{c:.4f}", ha="center", fontsize=9)
        ax.text(i + w/2, f + 0.003, f"{f:.4f}", ha="center", fontsize=9)

    ax.set_xlabel("Number of Clients (N)")
    ax.set_ylabel("AUROC")
    ax.set_title("Scalability - CI-FL vs FedAvg (Mortality, tau=0.1)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in ns])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(f"{SAVE_DIR}/scalability.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {SAVE_DIR}/scalability.png")


def plot_all_methods_comparison():
    """Comprehensive comparison bar chart with all methods."""
    # Mortality
    methods_m = ["Centralized", "FedProx", "HierFedAvg", "FedAvg",
                 "Random(30%)", "CI-FL\n(t=0.15)", "Local Only"]
    aurocs_m = [0.8534, 0.8184, 0.8167, 0.8161, 0.8161, 0.8082, 0.7996]
    colors_m = ["#A8DADC", "#457B9D", "#457B9D", "#457B9D",
                "#457B9D", "#E63946", "#2A9D8F"]

    # Sepsis
    methods_s = ["Centralized", "CI-FL\n(t=0.15)", "FedAvg",
                 "HierFedAvg", "Random(30%)", "Local Only"]
    aurocs_s = [0.8351, 0.8353, 0.8342, 0.8342, 0.8361, 0.8270]
    colors_s = ["#A8DADC", "#E63946", "#457B9D",
                "#457B9D", "#457B9D", "#2A9D8F"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    bars1 = ax1.bar(methods_m, aurocs_m, color=colors_m, alpha=0.85)
    for bar, v in zip(bars1, aurocs_m):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax1.set_ylabel("AUROC"); ax1.set_title("Mortality - All Methods Comparison")
    ax1.set_ylim(0.78, 0.86); ax1.grid(True, alpha=0.3, axis="y")
    ax1.tick_params(axis="x", rotation=15)

    bars2 = ax2.bar(methods_s, aurocs_s, color=colors_s, alpha=0.85)
    for bar, v in zip(bars2, aurocs_s):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("AUROC"); ax2.set_title("Sepsis - All Methods Comparison")
    ax2.set_ylim(0.82, 0.84); ax2.grid(True, alpha=0.3, axis="y")
    ax2.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(f"{SAVE_DIR}/all_methods_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {SAVE_DIR}/all_methods_comparison.png")


if __name__ == "__main__":
    import os
    os.makedirs(SAVE_DIR, exist_ok=True)
    plot_tau_sensitivity()
    plot_tau_bar()
    plot_k_sensitivity()
    plot_scalability()
    plot_all_methods_comparison()
    print("\nAll plots generated!")
