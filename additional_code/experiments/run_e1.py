#!/usr/bin/env python
"""E1: sweep client count N and cache size K with the paper's Transformer-LoRA setup.

Input data is the raw 48h time-series tensor of shape (N_stays, 48, 22). The
grid is N in {6, 20, 50}, K in {20, 50}, five seeds, T=50 rounds.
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


# Data loading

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


def run_experiment(args):
    root = Path(__file__).resolve().parents[1]
    results_csv = root / "results" / "e1.csv"
    figures_dir = root / "figures"
    figures_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ROUNDS = args.rounds
    TAU = args.tau
    EMA_ALPHA = args.ema_alpha
    ALPHA_DIR = args.alpha_dir

    model_cfg = {"d_model": 128, "n_layers": 6, "n_heads": 4, "lora_rank": 4, "dropout": 0.1}

    N_values = args.N_values
    K_values = args.K_values
    edge_map = {6: 2, 20: 4, 50: 5}

    total_configs = len(N_values) * len(K_values) * len(args.seeds)
    config_idx = 0

    for N in N_values:
        E = edge_map.get(N, max(1, N // 10))
        for K in K_values:
            for seed in args.seeds:
                config_idx += 1
                print(f"\n{'='*60}")
                print(f"[{config_idx}/{total_configs}] N={N}, K={K}, E={E}, seed={seed}")
                print(f"{'='*60}")
                set_seed(seed)

                ds = load_timeseries(args.data_path, args.task, seed)
                n_vars, seq_len = ds["n_vars"], ds["seq_len"]

                # Fresh model + pretraining for each (N, K, seed) cell.
                global_model = TransformerLoRA(
                    n_vars=n_vars, seq_len=seq_len,
                    d_model=model_cfg["d_model"], n_layers=model_cfg["n_layers"],
                    n_heads=model_cfg["n_heads"], lora_rank=model_cfg["lora_rank"],
                    dropout=model_cfg["dropout"],
                ).to(device)

                n_trainable = trainable_param_count(global_model)
                pretrain_base(global_model, ds["X_train"], ds["y_train"],
                              epochs=args.pretrain_epochs, lr=1e-3, batch_size=128, device=device)

                parts = dirichlet_partition(ds["y_train"], N, ALPHA_DIR, seed)
                print(f"Partitions: min={min(len(p) for p in parts)}, max={max(len(p) for p in parts)}")

                caches = [LoRAPatternCache(K, 0.5, 0.5) for _ in range(E)]
                bytes_per_update = n_trainable * 4
                cumulative_bytes = 0
                hit_rates = []

                for rnd in trange(1, ROUNDS + 1, desc=f"N={N} K={K} s={seed}"):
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
                    hit_rate = hits / max(1, hits + misses)
                    hit_rates.append(hit_rate)

                auroc, eval_loss = _evaluate(global_model, ds["X_test"], ds["y_test"], 256, device)
                # "Steady-state" hit rate is averaged over the last 20 rounds.
                ss_hr = np.mean(hit_rates[-20:]) if len(hit_rates) >= 20 else np.mean(hit_rates)
                ss_hr_std = np.std(hit_rates[-20:]) if len(hit_rates) >= 20 else np.std(hit_rates)

                append_csv_row(results_csv, {
                    "experiment": "E1",
                    "task": args.task,
                    "N": N, "E": E, "K": K,
                    "seed": seed,
                    "alpha_dir": ALPHA_DIR,
                    "rounds": ROUNDS,
                    "steady_state_hit_rate": ss_hr,
                    "steady_state_hit_rate_std": ss_hr_std,
                    "final_AUROC": auroc,
                    "total_comm_MB": cumulative_bytes / 1e6,
                    "trainable_params": n_trainable,
                    "status": "ok",
                    "error_message": "",
                })
                print(f"  => hit_rate={ss_hr:.3f}, AUROC={auroc:.4f}, comm={cumulative_bytes/1e6:.2f} MB")

    print(f"\nResults saved to {results_csv}")
    _plot_results(results_csv, figures_dir)


def _plot_results(csv_path, fig_dir):
    import pandas as pd
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        return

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
                            color="white" if matrix[i,j] < (matrix[~np.isnan(matrix)].mean()) else "black")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(fig_dir / fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {fig_dir / fname}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="processed/mimic_iv_timeseries_48h.npz")
    parser.add_argument("--task", default="mortality")
    parser.add_argument("--N_values", type=int, nargs="+", default=[6, 20, 50])
    parser.add_argument("--K_values", type=int, nargs="+", default=[20, 50])
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--ema_alpha", type=float, default=0.3)
    parser.add_argument("--alpha_dir", type=float, default=0.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    parser.add_argument("--pretrain_epochs", type=int, default=10)
    args = parser.parse_args()
    run_experiment(args)
