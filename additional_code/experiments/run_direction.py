#!/usr/bin/env python
"""Direction comparison: per-round cosine similarity analysis of client updates.

For each round, we log every client's LoRA update vector and compute:
  1. Pairwise cosine similarity among all client updates (direction consistency).
  2. For CI-FL: cosine similarity of hit updates with their matched cache slot,
     and miss updates with the nearest slot.
  3. Round-over-round direction stability: cosine similarity between each client's
     update at round t and round t-1.

This validates the paper's claim (Section VI.A) that LoRA updates have stable
directions — the core reason why cosine-based caching works.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cache import LoRAPatternCache, cosine
from src.lora_utils import flatten_trainable_params, add_update_to_trainable_params, trainable_param_count
from src.metrics import binary_auroc, binary_auprc
from src.model import TransformerLoRA, pretrain_base
from src.utils import set_seed, append_csv_row


def load_timeseries(npz_path: str, task: str = "mortality", seed: int = 42,
                    val_frac: float = 0.1, test_frac: float = 0.2):
    data = np.load(npz_path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data[f"y_{task}"].astype(np.int64)
    N = len(y)
    idx = np.arange(N)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_test = int(N * test_frac)
    n_val = int(N * val_frac)
    test_idx, val_idx, train_idx = idx[:n_test], idx[n_test:n_test+n_val], idx[n_test+n_val:]
    X_train = X[train_idx]
    mean = X_train.reshape(-1, X.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X.shape[-1]).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    def scale(arr):
        return ((arr - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    return {
        "X_train": scale(X[train_idx]), "y_train": y[train_idx], "train_idx": train_idx,
        "X_val": scale(X[val_idx]),     "y_val": y[val_idx],
        "X_test": scale(X[test_idx]),   "y_test": y[test_idx],
        "n_vars": X.shape[-1], "seq_len": X.shape[1],
    }


def dirichlet_partition(y, n_clients, alpha, seed, min_samples=8):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    client_indices = [[] for _ in range(n_clients)]
    for c in classes:
        c_idx = np.where(y == c)[0]
        rng.shuffle(c_idx)
        proportions = rng.dirichlet([alpha] * n_clients)
        proportions = proportions / proportions.sum()
        splits = (np.cumsum(proportions) * len(c_idx)).astype(int)[:-1]
        for i, chunk in enumerate(np.split(c_idx, splits)):
            client_indices[i].extend(chunk.tolist())
    out = [np.array(c, dtype=np.int64) for c in client_indices if len(c) >= min_samples]
    while len(out) < n_clients:
        largest = max(out, key=len)
        half = len(largest) // 2
        out.append(largest[half:].copy())
        out[-2] = largest[:half].copy()
    return out[:n_clients]


def _make_loader(X, y, idx, batch_size, seed):
    ds = TensorDataset(torch.from_numpy(X[idx]).float(), torch.from_numpy(y[idx]).float())
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)


def _train_local(model, loader, epochs, lr, wd, device):
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()


def _client_to_edge(cid, n_clients, n_edges):
    return min(n_edges - 1, int(cid * n_edges / n_clients))


def _pairwise_cosine_mean(vectors):
    """Mean pairwise cosine similarity among a list of vectors."""
    if len(vectors) < 2:
        return float("nan")
    sims = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sims.append(cosine(vectors[i], vectors[j]))
    return float(np.mean(sims))


def run_direction_analysis(args):
    root = Path(__file__).resolve().parents[1]
    results_csv = root / "results" / "direction_analysis.csv"
    results_csv.parent.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    N, E, K = args.N, args.E, args.K
    ROUNDS = args.rounds
    TAU = args.tau
    EMA_ALPHA = args.ema_alpha
    model_cfg = {"d_model": 128, "n_layers": 6, "n_heads": 4, "lora_rank": 4, "dropout": 0.1}

    total_configs = len(args.tasks) * len(args.seeds)
    config_idx = 0

    for task in args.tasks:
        for seed in args.seeds:
            config_idx += 1
            print(f"\n[{config_idx}/{total_configs}] task={task}, seed={seed}")

            set_seed(seed)
            ds = load_timeseries(args.data_path, task, seed)
            n_vars, seq_len = ds["n_vars"], ds["seq_len"]
            parts = dirichlet_partition(ds["y_train"], N, args.alpha_dir, seed)
            print(f"  partitions: {[len(p) for p in parts]}")

            set_seed(seed)
            global_model = TransformerLoRA(
                n_vars=n_vars, seq_len=seq_len,
                d_model=model_cfg["d_model"], n_layers=model_cfg["n_layers"],
                n_heads=model_cfg["n_heads"], lora_rank=model_cfg["lora_rank"],
                dropout=model_cfg["dropout"],
            ).to(device)
            pretrain_base(global_model, ds["X_train"], ds["y_train"],
                          epochs=args.pretrain_epochs, lr=1e-3, batch_size=128, device=device)

            caches = [LoRAPatternCache(K, 0.5, 0.5) for _ in range(E)]
            prev_updates = [None] * N

            for rnd in trange(1, ROUNDS + 1, desc=f"{task} s={seed}", leave=False):
                global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
                global_vec = flatten_trainable_params(global_model)

                cur_updates = []
                for cid, cidx in enumerate(parts):
                    if len(cidx) == 0:
                        cur_updates.append(None)
                        continue
                    local_model = TransformerLoRA(
                        n_vars=n_vars, seq_len=seq_len,
                        d_model=model_cfg["d_model"], n_layers=model_cfg["n_layers"],
                        n_heads=model_cfg["n_heads"], lora_rank=model_cfg["lora_rank"],
                        dropout=model_cfg["dropout"],
                    ).to(device)
                    local_model.load_state_dict(global_state)
                    loader = _make_loader(ds["X_train"], ds["y_train"], cidx, 64, seed + rnd * 1000 + cid)
                    _train_local(local_model, loader, 2, 3e-4, 1e-2, device)
                    update = flatten_trainable_params(local_model) - global_vec
                    cur_updates.append(update)

                valid_updates = [u for u in cur_updates if u is not None]
                pairwise_cos = _pairwise_cosine_mean(valid_updates)

                # Temporal stability: cosine(update_t, update_{t-1}) per client
                temporal_sims = []
                for cid in range(N):
                    if cur_updates[cid] is not None and prev_updates[cid] is not None:
                        temporal_sims.append(cosine(cur_updates[cid], prev_updates[cid]))
                temporal_stability = float(np.mean(temporal_sims)) if temporal_sims else float("nan")

                # Magnitude stats
                norms = [float(u.norm().item()) for u in valid_updates]
                norm_cv = float(np.std(norms) / max(np.mean(norms), 1e-12))

                # CI-FL cache decisions
                hit_sims, miss_sims = [], []
                forwarded = []
                hits, misses = 0, 0
                for cid in range(N):
                    if cur_updates[cid] is None:
                        continue
                    update = cur_updates[cid]
                    edge_id = _client_to_edge(cid, N, E)
                    cache = caches[edge_id]
                    slot_idx, best_sim = cache.lookup(update)
                    if slot_idx is not None and cache.is_hit(best_sim, TAU):
                        cache.update_on_hit(slot_idx, update, EMA_ALPHA, rnd)
                        hit_sims.append(best_sim)
                        hits += 1
                    else:
                        cache.insert_on_miss(update, rnd)
                        if slot_idx is not None:
                            miss_sims.append(best_sim)
                        forwarded.append(update)
                        misses += 1

                if forwarded:
                    mean_update = torch.stack(forwarded, dim=0).mean(dim=0)
                    add_update_to_trainable_params(global_model, mean_update)

                row = {
                    "task": task,
                    "seed": seed,
                    "round": rnd,
                    "pairwise_cosine_mean": pairwise_cos,
                    "temporal_stability": temporal_stability,
                    "norm_mean": float(np.mean(norms)),
                    "norm_std": float(np.std(norms)),
                    "norm_cv": norm_cv,
                    "hit_count": hits,
                    "miss_count": misses,
                    "hit_rate": hits / max(1, hits + misses),
                    "hit_sim_mean": float(np.mean(hit_sims)) if hit_sims else float("nan"),
                    "hit_sim_std": float(np.std(hit_sims)) if hit_sims else float("nan"),
                    "miss_sim_mean": float(np.mean(miss_sims)) if miss_sims else float("nan"),
                    "miss_sim_std": float(np.std(miss_sims)) if miss_sims else float("nan"),
                    "sim_gap": (float(np.mean(hit_sims)) - float(np.mean(miss_sims)))
                              if (hit_sims and miss_sims) else float("nan"),
                }
                append_csv_row(results_csv, row)

                prev_updates = cur_updates

    print(f"\nResults saved to {results_csv}")
    _print_summary(results_csv)
    _plot_results(results_csv, root / "figures")


def _print_summary(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    if df.empty:
        return
    print("\n" + "=" * 90)
    print("DIRECTION ANALYSIS SUMMARY")
    print("=" * 90)
    for task in df["task"].unique():
        sub = df[df["task"] == task]
        # Exclude warmup (first 10 rounds)
        steady = sub[sub["round"] > 10]
        print(f"\n--- {task.upper()} (rounds 11-{sub['round'].max()}, {len(sub['seed'].unique())} seeds) ---")
        print(f"  Pairwise cosine (cross-client):  {steady['pairwise_cosine_mean'].mean():.4f} +/- {steady['pairwise_cosine_mean'].std():.4f}")
        print(f"  Temporal stability (t vs t-1):   {steady['temporal_stability'].mean():.4f} +/- {steady['temporal_stability'].std():.4f}")
        print(f"  Norm CV (magnitude variation):   {steady['norm_cv'].mean():.4f} +/- {steady['norm_cv'].std():.4f}")
        print(f"  Hit similarity (cache match):    {steady['hit_sim_mean'].mean():.4f}")
        print(f"  Miss similarity (nearest slot):  {steady['miss_sim_mean'].mean():.4f}")
        sim_gap = steady["sim_gap"].dropna()
        if not sim_gap.empty:
            print(f"  Sim gap (hit - miss):            {sim_gap.mean():.4f} +/- {sim_gap.std():.4f}")


def _plot_results(csv_path, fig_dir):
    import pandas as pd
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available")
        return

    fig_dir.mkdir(exist_ok=True)
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    for task in df["task"].unique():
        sub = df[df["task"] == task]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # (0,0) Pairwise cosine + temporal stability over rounds
        ax = axes[0, 0]
        grouped = sub.groupby("round")
        rounds = sorted(sub["round"].unique())
        ax.plot(rounds, [grouped.get_group(r)["pairwise_cosine_mean"].mean() for r in rounds],
                label="Pairwise cosine", marker=".", markersize=3)
        ax.plot(rounds, [grouped.get_group(r)["temporal_stability"].mean() for r in rounds],
                label="Temporal stability", marker=".", markersize=3)
        ax.set_xlabel("Round")
        ax.set_ylabel("Cosine similarity")
        ax.set_title("Direction consistency over rounds")
        ax.legend()
        ax.set_ylim(-0.1, 1.1)

        # (0,1) Norm mean + std over rounds
        ax = axes[0, 1]
        norm_means = [grouped.get_group(r)["norm_mean"].mean() for r in rounds]
        norm_stds = [grouped.get_group(r)["norm_std"].mean() for r in rounds]
        ax.plot(rounds, norm_means, label="Mean norm", marker=".", markersize=3)
        ax.fill_between(rounds,
                         [m - s for m, s in zip(norm_means, norm_stds)],
                         [m + s for m, s in zip(norm_means, norm_stds)],
                         alpha=0.2)
        ax.set_xlabel("Round")
        ax.set_ylabel("L2 norm")
        ax.set_title("Update magnitude (stable direction, varying magnitude)")
        ax.legend()

        # (1,0) Hit vs miss similarity
        ax = axes[1, 0]
        hit_sims = [grouped.get_group(r)["hit_sim_mean"].mean() for r in rounds]
        miss_sims = [grouped.get_group(r)["miss_sim_mean"].mean() for r in rounds]
        ax.plot(rounds, hit_sims, label="Hit similarity", color="tab:green", marker=".", markersize=3)
        ax.plot(rounds, miss_sims, label="Miss similarity", color="tab:red", marker=".", markersize=3)
        threshold = 1.0 - 0.15  # tau=0.15 -> similarity >= 0.85
        ax.axhline(y=threshold, color="gray", linestyle="--", alpha=0.7, label=f"τ threshold ({threshold:.2f})")
        ax.set_xlabel("Round")
        ax.set_ylabel("Cosine similarity with nearest slot")
        ax.set_title("Cache hit vs miss: similarity to matched slot")
        ax.legend()
        ax.set_ylim(-0.1, 1.1)

        # (1,1) Hit rate over rounds
        ax = axes[1, 1]
        ax.plot(rounds, [grouped.get_group(r)["hit_rate"].mean() for r in rounds],
                color="tab:blue", marker=".", markersize=3)
        ax.set_xlabel("Round")
        ax.set_ylabel("Hit rate")
        ax.set_title("Cache hit rate over rounds")
        ax.set_ylim(-0.05, 1.05)

        plt.suptitle(f"Direction Analysis — {task.capitalize()}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        out_path = fig_dir / f"direction_analysis_{task}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="processed/mimic_iv_timeseries_48h.npz")
    parser.add_argument("--tasks", nargs="+", default=["mortality"])
    parser.add_argument("--N", type=int, default=6)
    parser.add_argument("--E", type=int, default=2)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--ema_alpha", type=float, default=0.3)
    parser.add_argument("--alpha_dir", type=float, default=0.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    parser.add_argument("--pretrain_epochs", type=int, default=10)
    args = parser.parse_args()
    run_direction_analysis(args)
