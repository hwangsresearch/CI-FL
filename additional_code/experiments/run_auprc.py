#!/usr/bin/env python
"""Recompute AUROC + AUPRC for the main-table configurations (mortality & sepsis).

Uses the same deterministic seeding and partitioning as run_w5.py, so the
trained models are identical — this just adds AUPRC to the evaluation.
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


def _run_cifl(global_model, ds, parts, N, E, K, TAU, EMA_ALPHA, ROUNDS, n_trainable, model_cfg, seed, device):
    n_vars, seq_len = ds["n_vars"], ds["seq_len"]
    caches = [LoRAPatternCache(K, 0.5, 0.5) for _ in range(E)]
    bytes_per_update = n_trainable * 4
    cumulative_bytes = 0
    hit_rates = []

    for rnd in trange(1, ROUNDS + 1, desc="CI-FL", leave=False):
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
        hit_rates.append(hits / max(1, hits + misses))

    auroc, auprc = _evaluate(global_model, ds["X_test"], ds["y_test"], 256, device)
    ss_hr = float(np.mean(hit_rates[-20:])) if len(hit_rates) >= 20 else float(np.mean(hit_rates))
    return auroc, auprc, ss_hr, cumulative_bytes / 1e6


def _run_fedavg(global_model, ds, parts, N, ROUNDS, model_cfg, n_trainable, seed, device):
    n_vars, seq_len = ds["n_vars"], ds["seq_len"]
    bytes_per_update = n_trainable * 4
    cumulative_bytes = 0

    for rnd in trange(1, ROUNDS + 1, desc="FedAvg", leave=False):
        global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
        global_vec = flatten_trainable_params(global_model)
        updates = []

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
            updates.append(update)

        if updates:
            mean_update = torch.stack(updates, dim=0).mean(dim=0)
            add_update_to_trainable_params(global_model, mean_update)
        cumulative_bytes += len(updates) * bytes_per_update

    auroc, auprc = _evaluate(global_model, ds["X_test"], ds["y_test"], 256, device)
    return auroc, auprc, cumulative_bytes / 1e6


def run_experiment(args):
    root = Path(__file__).resolve().parents[1]
    results_csv = root / "results" / "auprc_main.csv"
    results_csv.parent.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    N, E, K = args.N, args.E, args.K
    ROUNDS = args.rounds
    TAU = args.tau
    EMA_ALPHA = args.ema_alpha
    model_cfg = {"d_model": 128, "n_layers": 6, "n_heads": 4, "lora_rank": 4, "dropout": 0.1}

    tasks = args.tasks
    methods = ["FedAvg", "CI-FL"]
    alpha_dir = args.alpha_dir

    total_configs = len(tasks) * len(args.seeds) * len(methods)
    config_idx = 0

    for task in tasks:
        for seed in args.seeds:
            set_seed(seed)
            ds = load_timeseries(args.data_path, task, seed)
            n_vars, seq_len = ds["n_vars"], ds["seq_len"]
            parts = dirichlet_partition(ds["y_train"], N, alpha_dir, seed)
            pos_rate = float(ds["y_test"].mean())
            print(f"\ntask={task}, seed={seed}, pos_rate={pos_rate:.4f}: partitions {[len(p) for p in parts]}")

            for method in methods:
                config_idx += 1
                print(f"\n[{config_idx}/{total_configs}] task={task}, seed={seed}, method={method}")

                set_seed(seed)
                global_model = TransformerLoRA(
                    n_vars=n_vars, seq_len=seq_len,
                    d_model=model_cfg["d_model"], n_layers=model_cfg["n_layers"],
                    n_heads=model_cfg["n_heads"], lora_rank=model_cfg["lora_rank"],
                    dropout=model_cfg["dropout"],
                ).to(device)
                n_trainable = trainable_param_count(global_model)
                pretrain_base(global_model, ds["X_train"], ds["y_train"],
                              epochs=args.pretrain_epochs, lr=1e-3, batch_size=128, device=device)

                row = {
                    "task": task,
                    "method": method,
                    "seed": seed,
                    "alpha_dir": alpha_dir,
                    "N": N, "E": E, "K": K,
                    "rounds": ROUNDS,
                    "AUROC": "",
                    "AUPRC": "",
                    "hit_rate": "",
                    "total_comm_MB": "",
                    "trainable_params": n_trainable,
                    "test_pos_rate": pos_rate,
                    "status": "ok",
                    "error_message": "",
                }

                try:
                    if method == "CI-FL":
                        auroc, auprc, hr, comm = _run_cifl(global_model, ds, parts, N, E, K, TAU, EMA_ALPHA, ROUNDS, n_trainable, model_cfg, seed, device)
                        row["AUROC"] = auroc
                        row["AUPRC"] = auprc
                        row["hit_rate"] = hr
                        row["total_comm_MB"] = comm
                    else:
                        auroc, auprc, comm = _run_fedavg(global_model, ds, parts, N, ROUNDS, model_cfg, n_trainable, seed, device)
                        row["AUROC"] = auroc
                        row["AUPRC"] = auprc
                        row["total_comm_MB"] = comm
                    print(f"  => AUROC={auroc:.4f}, AUPRC={auprc:.4f}, comm={comm:.2f} MB" +
                          (f", hit_rate={hr:.3f}" if method == "CI-FL" else ""))
                except Exception as exc:
                    row["status"] = "failed"
                    row["error_message"] = repr(exc)
                    print(f"  => FAILED: {exc}")

                append_csv_row(results_csv, row)

    print(f"\nResults saved to {results_csv}")

    # Print summary table
    _print_summary(results_csv)


def _print_summary(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    if df.empty:
        return
    print("\n" + "=" * 80)
    print("SUMMARY: AUROC and AUPRC by task and method")
    print("=" * 80)
    for task in df["task"].unique():
        print(f"\n--- {task.upper()} (pos_rate ~ {df[df['task']==task]['test_pos_rate'].iloc[0]:.3f}) ---")
        for method in ["FedAvg", "CI-FL"]:
            sub = df[(df["task"] == task) & (df["method"] == method)]
            if sub.empty:
                continue
            auroc_mean, auroc_std = sub["AUROC"].mean(), sub["AUROC"].std()
            auprc_mean, auprc_std = sub["AUPRC"].mean(), sub["AUPRC"].std()
            print(f"  {method:8s}  AUROC={auroc_mean:.4f}+/-{auroc_std:.4f}  AUPRC={auprc_mean:.4f}+/-{auprc_std:.4f}")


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
