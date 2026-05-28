"""
Generate publication-quality plots from experiment results.
"""

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "figure.dpi": 150,
})

COLORS = {"cifl": "#E63946", "fedavg": "#457B9D", "local_only": "#2A9D8F"}
LABELS = {"cifl": "CI-FL (Ours)", "fedavg": "FedAvg", "local_only": "Local Only"}
EVAL_INTERVAL = 5


def load_results():
    with open("results/full_experiment_results.json", "r") as f:
        return json.load(f)


def plot_convergence(results, task, metric="auroc", save_dir="results/figures"):
    """Plot convergence curve (metric vs round)."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for method in ["cifl", "fedavg", "local_only"]:
        data = results[task][method]
        rounds = data["round"]
        values = data[metric]

        # Filter to evaluation points (non-zero values)
        eval_rounds = [r for r, v in zip(rounds, values) if v > 0]
        eval_values = [v for v in values if v > 0]

        ax.plot(eval_rounds, eval_values, "-o", color=COLORS[method],
                label=LABELS[method], linewidth=2, markersize=5)

    ax.set_xlabel("Communication Round")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{task.capitalize()} Prediction - {metric.upper()} Convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{save_dir}/{task}_{metric}_convergence.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_dir}/{task}_{metric}_convergence.png")


def plot_loss_convergence(results, task, save_dir="results/figures"):
    """Plot training loss convergence."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for method in ["cifl", "fedavg", "local_only"]:
        data = results[task][method]
        ax.plot(data["round"], data["train_loss"], color=COLORS[method],
                label=LABELS[method], linewidth=2, alpha=0.8)

    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Training Loss")
    ax.set_title(f"{task.capitalize()} Prediction - Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{save_dir}/{task}_loss_convergence.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_dir}/{task}_loss_convergence.png")


def plot_communication_cost(results, save_dir="results/figures"):
    """Bar chart comparing communication cost across methods and tasks."""
    fig, ax = plt.subplots(figsize=(8, 5))

    tasks = list(results.keys())
    x = range(len(tasks))
    width = 0.25

    for i, method in enumerate(["cifl", "fedavg"]):
        comm_values = []
        for task in tasks:
            data = results[task][method]
            if method == "cifl":
                comm = data.get("final_comm", {}).get("total_mb_received", 0)
            else:
                comm = data.get("final_comm_mb", 0)
            comm_values.append(comm)

        bars = ax.bar([xi + i * width for xi in x], comm_values, width,
                      label=LABELS[method], color=COLORS[method], alpha=0.85)

        # Add value labels on bars
        for bar, val in zip(bars, comm_values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=10)

    ax.set_xlabel("Task")
    ax.set_ylabel("Communication Cost (MB)")
    ax.set_title("Communication Cost Comparison")
    ax.set_xticks([xi + width/2 for xi in x])
    ax.set_xticklabels([t.capitalize() for t in tasks])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{save_dir}/communication_cost.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_dir}/communication_cost.png")


def plot_cache_hit_rate(results, task, save_dir="results/figures"):
    """Plot cache hit rate over rounds (CI-FL only)."""
    fig, ax = plt.subplots(figsize=(8, 5))

    data = results[task]["cifl"]
    ax.plot(data["round"], data["cache_hit_rate"], "-o", color=COLORS["cifl"],
            linewidth=2, markersize=3)
    ax.axhline(y=sum(data["cache_hit_rate"])/len(data["cache_hit_rate"]),
               color="gray", linestyle="--", alpha=0.5, label="Average")

    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Cache Hit Rate")
    ax.set_title(f"{task.capitalize()} - Cache Hit Rate Over Training")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{save_dir}/{task}_cache_hit_rate.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_dir}/{task}_cache_hit_rate.png")


def plot_final_comparison_bar(results, save_dir="results/figures"):
    """Grouped bar chart: AUROC comparison across tasks and methods."""
    fig, ax = plt.subplots(figsize=(8, 5))

    tasks = list(results.keys())
    methods = ["cifl", "fedavg", "local_only"]
    x = range(len(tasks))
    width = 0.22

    for i, method in enumerate(methods):
        aurocs = []
        for task in tasks:
            fm = results[task][method].get("final_metrics", {})
            aurocs.append(fm.get("auroc", 0))

        bars = ax.bar([xi + i * width for xi in x], aurocs, width,
                      label=LABELS[method], color=COLORS[method], alpha=0.85)

        for bar, val in zip(bars, aurocs):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Task")
    ax.set_ylabel("AUROC")
    ax.set_title("Final AUROC Comparison")
    ax.set_xticks([xi + width for xi in x])
    ax.set_xticklabels([t.capitalize() for t in tasks])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0.4, 1.0)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{save_dir}/final_auroc_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_dir}/final_auroc_comparison.png")


def main():
    results = load_results()

    for task in results.keys():
        plot_convergence(results, task, "auroc")
        plot_convergence(results, task, "f1")
        plot_loss_convergence(results, task)
        plot_cache_hit_rate(results, task)

    plot_communication_cost(results)
    plot_final_comparison_bar(results)
    print("\nAll plots generated!")


if __name__ == "__main__":
    main()
