#!/usr/bin/env python
"""Saturation experiment with the paper's Transformer-LoRA setup.

Runs on the raw 48h time-series tensor (N, 48, 22) — not the aggregated tabular
features — and uses the same architecture as the paper: d_model=128, L=6, h=4,
LoRA r=4 on Q/V.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cache import LoRAPatternCache
from src.lora_utils import flatten_trainable_params, add_update_to_trainable_params, trainable_param_count
from src.metrics import binary_auroc
from src.model import TransformerLoRA, pretrain_base
from src.utils import set_seed, append_csv_row


# Data loading and preprocessing

def load_timeseries(npz_path: str, task: str = "mortality", seed: int = 42,
                    val_frac: float = 0.1, test_frac: float = 0.2):
    """Load the (N, 48, 22) tensor, split it, and z-score each variable."""
    data = np.load(npz_path, allow_pickle=True)
    X = data["X"].astype(np.float32)            # (N, 48, 22)
    y = data[f"y_{task}"].astype(np.int64)      # (N,)

    N = len(y)
    idx = np.arange(N)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_test = int(N * test_frac)
    n_val = int(N * val_frac)
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    # Per-variable mean/std computed on the training split only; we flatten the
    # (stays, time) axes so the stats are taken across both.
    X_train = X[train_idx]
    mean = X_train.reshape(-1, X.shape[-1]).mean(axis=0)     # (22,)
    std = X_train.reshape(-1, X.shape[-1]).std(axis=0)        # (22,)
    std = np.where(std < 1e-6, 1.0, std)

    def scale(arr):
        return ((arr - mean[np.newaxis, np.newaxis, :]) / std[np.newaxis, np.newaxis, :]).astype(np.float32)

    return {
        "X_train": scale(X[train_idx]), "y_train": y[train_idx], "train_idx": train_idx,
        "X_val": scale(X[val_idx]),     "y_val": y[val_idx],     "val_idx": val_idx,
        "X_test": scale(X[test_idx]),   "y_test": y[test_idx],   "test_idx": test_idx,
        "n_vars": X.shape[-1],
        "seq_len": X.shape[1],
    }


# Partitioning

def dirichlet_partition(y: np.ndarray, n_clients: int, alpha: float, seed: int,
                        min_samples: int = 8) -> list[np.ndarray]:
    """Non-IID partition using class-wise Dirichlet sampling."""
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
    # Drop any clients that ended up below the minimum sample count.
    out = [np.array(c, dtype=np.int64) for c in client_indices if len(c) >= min_samples]
    # If filtering left us short, refill by splitting the biggest client in half.
    while len(out) < n_clients:
        largest = max(out, key=len)
        half = len(largest) // 2
        out.append(largest[half:].copy())
        out[-2] = largest[:half].copy()
    return out[:n_clients]


# Training helpers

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


@torch.no_grad()
def _evaluate(model, X, y, batch_size, device):
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float()), batch_size=batch_size)
    scores, losses = [], []
    loss_fn = nn.BCEWithLogitsLoss()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        losses.append(loss_fn(logits, yb).item())
        scores.append(torch.sigmoid(logits).cpu().numpy())
    return binary_auroc(y, np.concatenate(scores)), float(np.mean(losses))


def _client_to_edge(cid, n_clients, n_edges):
    return min(n_edges - 1, int(cid * n_edges / n_clients))


def _cache_diag(caches):
    diags = [c.diagnostics() for c in caches]
    out = {}
    for key in ("mean_slot_ema_cosine", "mean_cumulative_slot_drift"):
        vals = [d[key] for d in diags if np.isfinite(d[key])]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


# Main FL simulation loop

def run_experiment(args):
    root = Path(__file__).resolve().parents[1]
    results_csv = root / "results" / "saturation.csv"
    figures_dir = root / "figures"
    figures_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    N, E, K = args.N, args.E, args.K
    ROUNDS = args.rounds
    TAU = args.tau
    EMA_ALPHA = args.ema_alpha
    ALPHA_DIR = args.alpha_dir

    model_cfg = {
        "d_model": 128, "n_layers": 6, "n_heads": 4,
        "lora_rank": 4, "dropout": 0.1,
    }

    for seed in args.seeds:
        print(f"\n{'='*60}")
        print(f"Seed {seed}")
        print(f"{'='*60}")
        set_seed(seed)

        ds = load_timeseries(args.data_path, args.task, seed)
        n_vars = ds["n_vars"]
        seq_len = ds["seq_len"]
        print(f"Data: X_train={ds['X_train'].shape}, n_vars={n_vars}, seq_len={seq_len}")
        print(f"Task: {args.task}, pos_rate={ds['y_train'].mean():.3f}")

        # Build the global model and pretrain its base before FL kicks off.
        model_cfg["n_vars"] = n_vars
        model_cfg["seq_len"] = seq_len
        global_model = TransformerLoRA(
            n_vars=n_vars, seq_len=seq_len,
            d_model=model_cfg["d_model"], n_layers=model_cfg["n_layers"],
            n_heads=model_cfg["n_heads"], lora_rank=model_cfg["lora_rank"],
            dropout=model_cfg["dropout"],
        ).to(device)

        n_trainable = trainable_param_count(global_model)
        n_total = sum(p.numel() for p in global_model.parameters())
        print(f"Model: {n_total:,} total params, {n_trainable:,} trainable (LoRA)")

        print("Pretraining base model...")
        pretrain_base(global_model, ds["X_train"], ds["y_train"],
                      epochs=args.pretrain_epochs, lr=1e-3, batch_size=128, device=device)
        auroc0, _ = _evaluate(global_model, ds["X_test"], ds["y_test"], 256, device)
        print(f"Post-pretrain AUROC (LoRA reset): {auroc0:.4f}")

        parts = dirichlet_partition(ds["y_train"], N, ALPHA_DIR, seed)
        print(f"Partitions: {[len(p) for p in parts]}")

        # One pattern cache per edge.
        caches = [LoRAPatternCache(K, 0.5, 0.5) for _ in range(E)]
        bytes_per_update = n_trainable * 4

        # Snapshot the pretrained weights so local models can copy them in.
        pretrained_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}

        cumulative_bytes = 0
        for rnd in trange(1, ROUNDS + 1, desc=f"FL seed={seed}"):
            global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
            global_vec = flatten_trainable_params(global_model)
            forwarded = []
            hits, misses = 0, 0

            for cid, cidx in enumerate(parts):
                if len(cidx) == 0:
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

                edge_id = _client_to_edge(cid, N, E)
                cache = caches[edge_id]
                slot_idx, best_sim = cache.lookup(update)
                if slot_idx is not None and cache.is_hit(best_sim, TAU):
                    cache.update_on_hit(slot_idx, update, EMA_ALPHA, rnd)
                    hits += 1
                else:
                    cache.insert_on_miss(update, rnd)
                    forwarded.append(update)
                    misses += 1

            if forwarded:
                mean_update = torch.stack(forwarded, dim=0).mean(dim=0)
                add_update_to_trainable_params(global_model, mean_update)
            cumulative_bytes += len(forwarded) * bytes_per_update

            auroc, eval_loss = _evaluate(global_model, ds["X_test"], ds["y_test"], 256, device)
            hit_rate = hits / max(1, hits + misses)
            diag = _cache_diag(caches)

            append_csv_row(results_csv, {
                "experiment": "saturation",
                "task": args.task,
                "round": rnd,
                "seed": seed,
                "N": N, "E": E, "K": K,
                "hit_rate_t": hit_rate,
                "miss_rate_t": misses / max(1, hits + misses),
                "miss_count_t": misses,
                "forwarded_updates_t": len(forwarded),
                "total_comm_MB_t": cumulative_bytes / 1e6,
                "AUROC_t": auroc,
                "mean_slot_ema_cosine_t": diag.get("mean_slot_ema_cosine", float("nan")),
                "mean_cumulative_slot_drift_t": diag.get("mean_cumulative_slot_drift", float("nan")),
                "novel_pattern_arrival_rate_t": misses / max(1, N),
                "trainable_params": n_trainable,
                "status": "ok",
                "error_message": "",
            })

        final_auroc, _ = _evaluate(global_model, ds["X_test"], ds["y_test"], 256, device)
        print(f"Seed {seed} done — final AUROC: {final_auroc:.4f}")

    print("\nGenerating plots...")
    _plot_results(results_csv, figures_dir)
    print(f"Results saved to {results_csv}")


def _plot_results(csv_path: Path, fig_dir: Path):
    """Plot the hit-rate, AUROC, and novel-pattern arrival curves."""
    import pandas as pd
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plots")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    grouped = df.groupby("round")
    rounds = grouped["round"].first()

    ax = axes[0]
    hr_mean = grouped["hit_rate_t"].mean()
    hr_std = grouped["hit_rate_t"].std().fillna(0)
    ax.plot(rounds, hr_mean, "b-", linewidth=1.5)
    ax.fill_between(rounds, hr_mean - hr_std, hr_mean + hr_std, alpha=0.2, color="b")
    ax.set_xlabel("Round")
    ax.set_ylabel("Hit rate")
    ax.set_title("Cache hit rate")
    ax.set_ylim(-0.05, 1.05)

    ax = axes[1]
    auroc_mean = grouped["AUROC_t"].mean()
    auroc_std = grouped["AUROC_t"].std().fillna(0)
    ax.plot(rounds, auroc_mean, "g-", linewidth=1.5)
    ax.fill_between(rounds, auroc_mean - auroc_std, auroc_mean + auroc_std, alpha=0.2, color="g")
    ax.set_xlabel("Round")
    ax.set_ylabel("AUROC")
    ax.set_title("Test AUROC")

    ax = axes[2]
    novel_mean = grouped["novel_pattern_arrival_rate_t"].mean()
    novel_std = grouped["novel_pattern_arrival_rate_t"].std().fillna(0)
    ax.plot(rounds, novel_mean, "r-", linewidth=1.5)
    ax.fill_between(rounds, novel_mean - novel_std, novel_mean + novel_std, alpha=0.2, color="r")
    ax.set_xlabel("Round")
    ax.set_ylabel("Misses / N")
    ax.set_title("Novel pattern arrival rate")

    plt.tight_layout()
    plt.savefig(fig_dir / "saturation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {fig_dir / 'saturation.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="processed/mimic_iv_timeseries_48h.npz")
    parser.add_argument("--task", default="sepsis")
    parser.add_argument("--N", type=int, default=6)
    parser.add_argument("--E", type=int, default=2)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--ema_alpha", type=float, default=0.3)
    parser.add_argument("--alpha_dir", type=float, default=0.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--pretrain_epochs", type=int, default=10)
    args = parser.parse_args()
    run_experiment(args)
