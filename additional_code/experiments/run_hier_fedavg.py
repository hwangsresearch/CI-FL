#!/usr/bin/env python
"""Hier-FedAvg baseline: hierarchical FedAvg with edge-level aggregation.

In standard FedAvg every client update goes to the central server (N uploads/round).
Hier-FedAvg groups clients under E edge servers; each edge averages its clients'
updates locally and forwards only the edge aggregate (E uploads/round). This is
the natural hierarchical baseline — it captures the communication reduction from
the two-tier topology without CI-FL's cache-based filtering.

We run FedAvg, Hier-FedAvg, and CI-FL side-by-side for a fair comparison on the
same partitions and pretrained model.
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


@torch.no_grad()
def _evaluate(model, X, y, batch_size, device):
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float()), batch_size=batch_size)
    scores = []
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        scores.append(torch.sigmoid(logits).cpu().numpy())
    y_score = np.concatenate(scores)
    return binary_auroc(y, y_score), binary_auprc(y, y_score)


def _client_to_edge(cid, n_clients, n_edges):
    return min(n_edges - 1, int(cid * n_edges / n_clients))


def _collect_client_updates(global_model, ds, parts, model_cfg, seed, rnd, device):
    """Train all clients and return their update vectors."""
    n_vars, seq_len = ds["n_vars"], ds["seq_len"]
    global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    global_vec = flatten_trainable_params(global_model)
    updates = []
    for cid, cidx in enumerate(parts):
        if len(cidx) == 0:
            updates.append(None)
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
        updates.append(update)
    return updates


def _run_fedavg(global_model, ds, parts, N, ROUNDS, model_cfg, n_trainable, seed, device):
    bytes_per_update = n_trainable * 4
    cumulative_bytes = 0
    for rnd in trange(1, ROUNDS + 1, desc="FedAvg", leave=False):
        updates = _collect_client_updates(global_model, ds, parts, model_cfg, seed, rnd, device)
        valid = [u for u in updates if u is not None]
        if valid:
            mean_update = torch.stack(valid, dim=0).mean(dim=0)
            add_update_to_trainable_params(global_model, mean_update)
        cumulative_bytes += len(valid) * bytes_per_update
    auroc, auprc = _evaluate(global_model, ds["X_test"], ds["y_test"], 256, device)
    return auroc, auprc, cumulative_bytes / 1e6


def _run_hier_fedavg(global_model, ds, parts, N, E, ROUNDS, model_cfg, n_trainable, seed, device):
    """Hier-FedAvg: edge servers average their clients' updates, then forward
    only the E edge aggregates to the central server."""
    bytes_per_update = n_trainable * 4
    cumulative_bytes = 0
    for rnd in trange(1, ROUNDS + 1, desc="Hier-FedAvg", leave=False):
        updates = _collect_client_updates(global_model, ds, parts, model_cfg, seed, rnd, device)

        edge_aggregates = []
        for edge_id in range(E):
            edge_updates = []
            for cid in range(N):
                if _client_to_edge(cid, N, E) == edge_id and updates[cid] is not None:
                    edge_updates.append(updates[cid])
            if edge_updates:
                edge_aggregates.append(torch.stack(edge_updates, dim=0).mean(dim=0))

        if edge_aggregates:
            global_update = torch.stack(edge_aggregates, dim=0).mean(dim=0)
            add_update_to_trainable_params(global_model, global_update)
        cumulative_bytes += len(edge_aggregates) * bytes_per_update

    auroc, auprc = _evaluate(global_model, ds["X_test"], ds["y_test"], 256, device)
    return auroc, auprc, cumulative_bytes / 1e6


def _run_cifl(global_model, ds, parts, N, E, K, TAU, EMA_ALPHA, ROUNDS, n_trainable, model_cfg, seed, device):
    caches = [LoRAPatternCache(K, 0.5, 0.5) for _ in range(E)]
    bytes_per_update = n_trainable * 4
    cumulative_bytes = 0
    hit_rates = []

    for rnd in trange(1, ROUNDS + 1, desc="CI-FL", leave=False):
        updates = _collect_client_updates(global_model, ds, parts, model_cfg, seed, rnd, device)
        forwarded = []
        hits, misses = 0, 0

        for cid in range(N):
            if updates[cid] is None:
                continue
            update = updates[cid]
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
        hit_rates.append(hits / max(1, hits + misses))

    auroc, auprc = _evaluate(global_model, ds["X_test"], ds["y_test"], 256, device)
    ss_hr = float(np.mean(hit_rates[-20:])) if len(hit_rates) >= 20 else float(np.mean(hit_rates))
    return auroc, auprc, ss_hr, cumulative_bytes / 1e6


def _make_fresh_model(ds, model_cfg, seed, pretrain_epochs, device):
    """Build, pretrain, and return a fresh model. Returns (model, n_trainable)."""
    n_vars, seq_len = ds["n_vars"], ds["seq_len"]
    set_seed(seed)
    model = TransformerLoRA(
        n_vars=n_vars, seq_len=seq_len,
        d_model=model_cfg["d_model"], n_layers=model_cfg["n_layers"],
        n_heads=model_cfg["n_heads"], lora_rank=model_cfg["lora_rank"],
        dropout=model_cfg["dropout"],
    ).to(device)
    n_trainable = trainable_param_count(model)
    pretrain_base(model, ds["X_train"], ds["y_train"],
                  epochs=pretrain_epochs, lr=1e-3, batch_size=128, device=device)
    return model, n_trainable


def run_experiment(args):
    root = Path(__file__).resolve().parents[1]
    results_csv = root / "results" / "hier_fedavg.csv"
    results_csv.parent.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    N, E, K = args.N, args.E, args.K
    ROUNDS = args.rounds
    TAU = args.tau
    EMA_ALPHA = args.ema_alpha
    model_cfg = {"d_model": 128, "n_layers": 6, "n_heads": 4, "lora_rank": 4, "dropout": 0.1}

    methods = ["FedAvg", "Hier-FedAvg", "CI-FL"]
    total_configs = len(args.tasks) * len(args.seeds) * len(methods)
    config_idx = 0

    for task in args.tasks:
        for seed in args.seeds:
            set_seed(seed)
            ds = load_timeseries(args.data_path, task, seed)
            parts = dirichlet_partition(ds["y_train"], N, args.alpha_dir, seed)
            pos_rate = float(ds["y_test"].mean())
            print(f"\ntask={task}, seed={seed}, pos_rate={pos_rate:.4f}: partitions {[len(p) for p in parts]}")

            for method in methods:
                config_idx += 1
                print(f"\n[{config_idx}/{total_configs}] task={task}, seed={seed}, method={method}")

                global_model, n_trainable = _make_fresh_model(ds, model_cfg, seed, args.pretrain_epochs, device)

                row = {
                    "task": task, "method": method, "seed": seed,
                    "alpha_dir": args.alpha_dir,
                    "N": N, "E": E, "K": K, "rounds": ROUNDS,
                    "AUROC": "", "AUPRC": "", "hit_rate": "",
                    "total_comm_MB": "", "trainable_params": n_trainable,
                    "test_pos_rate": pos_rate,
                    "status": "ok", "error_message": "",
                }

                try:
                    if method == "FedAvg":
                        auroc, auprc, comm = _run_fedavg(global_model, ds, parts, N, ROUNDS, model_cfg, n_trainable, seed, device)
                        row.update(AUROC=auroc, AUPRC=auprc, total_comm_MB=comm)
                        print(f"  => AUROC={auroc:.4f}, AUPRC={auprc:.4f}, comm={comm:.2f} MB")
                    elif method == "Hier-FedAvg":
                        auroc, auprc, comm = _run_hier_fedavg(global_model, ds, parts, N, E, ROUNDS, model_cfg, n_trainable, seed, device)
                        row.update(AUROC=auroc, AUPRC=auprc, total_comm_MB=comm)
                        print(f"  => AUROC={auroc:.4f}, AUPRC={auprc:.4f}, comm={comm:.2f} MB")
                    elif method == "CI-FL":
                        auroc, auprc, hr, comm = _run_cifl(global_model, ds, parts, N, E, K, TAU, EMA_ALPHA, ROUNDS, n_trainable, model_cfg, seed, device)
                        row.update(AUROC=auroc, AUPRC=auprc, hit_rate=hr, total_comm_MB=comm)
                        print(f"  => AUROC={auroc:.4f}, AUPRC={auprc:.4f}, comm={comm:.2f} MB, hit_rate={hr:.3f}")
                except Exception as exc:
                    row["status"] = "failed"
                    row["error_message"] = repr(exc)
                    print(f"  => FAILED: {exc}")

                append_csv_row(results_csv, row)

    print(f"\nResults saved to {results_csv}")
    _print_summary(results_csv)
    _plot_results(results_csv, root / "figures")


def _print_summary(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    if df.empty:
        return
    print("\n" + "=" * 90)
    print("SUMMARY: FedAvg vs Hier-FedAvg vs CI-FL")
    print("=" * 90)
    for task in df["task"].unique():
        print(f"\n--- {task.upper()} ---")
        print(f"  {'Method':<14s}  {'AUROC':>18s}  {'AUPRC':>18s}  {'Comm (MB)':>12s}")
        for method in ["FedAvg", "Hier-FedAvg", "CI-FL"]:
            sub = df[(df["task"] == task) & (df["method"] == method)]
            if sub.empty:
                continue
            auroc_s = f"{sub['AUROC'].mean():.4f}+/-{sub['AUROC'].std():.4f}"
            auprc_s = f"{sub['AUPRC'].mean():.4f}+/-{sub['AUPRC'].std():.4f}"
            comm_s = f"{sub['total_comm_MB'].mean():.2f}"
            print(f"  {method:<14s}  {auroc_s:>18s}  {auprc_s:>18s}  {comm_s:>12s}")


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
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        methods = ["FedAvg", "Hier-FedAvg", "CI-FL"]
        colors = {"FedAvg": "tab:orange", "Hier-FedAvg": "tab:green", "CI-FL": "tab:blue"}

        # Left: AUROC comparison
        ax = axes[0]
        auroc_means = [sub[sub["method"] == m]["AUROC"].mean() for m in methods]
        auroc_stds = [sub[sub["method"] == m]["AUROC"].std() for m in methods]
        bars = ax.bar(methods, auroc_means, yerr=auroc_stds, capsize=5,
                      color=[colors[m] for m in methods], alpha=0.8)
        ax.set_ylabel("AUROC")
        ax.set_title(f"{task.capitalize()} — AUROC")
        ax.set_ylim(min(auroc_means) - 0.03, max(auroc_means) + 0.03)

        # Right: Communication comparison
        ax = axes[1]
        comm_means = [sub[sub["method"] == m]["total_comm_MB"].mean() for m in methods]
        ax.bar(methods, comm_means, color=[colors[m] for m in methods], alpha=0.8)
        ax.set_ylabel("Total Communication (MB)")
        ax.set_title(f"{task.capitalize()} — Communication")

        plt.tight_layout()
        out_path = fig_dir / f"hier_fedavg_{task}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="processed/mimic_iv_timeseries_48h.npz")
    parser.add_argument("--tasks", nargs="+", default=["mortality", "sepsis"])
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
    run_experiment(args)
