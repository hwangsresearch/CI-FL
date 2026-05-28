#!/usr/bin/env python
"""Direction comparison (Exp 1) + Random-drop matched baseline (Exp 2).

Per round, three trajectories are maintained: FedAvg, CI-FL, Random Drop.
Each round we:
  (a) Train all N clients from the CI-FL global state and use those updates as
      the shared starting point for the direction comparison: compute
      mu_fedavg, mu_cifl (forwarded only) and mu_randdrop (matched drop ratio)
      from the same set of N updates.
  (b) Separately train all N clients from the FedAvg and Random-Drop global
      states to advance their own trajectories so AUROC is comparable.

Outputs:
  results/direction_comparison.csv
  results/random_drop.csv
  figures/direction_comparison.png
  figures/random_drop.png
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

from src.cache import LoRAPatternCache, cosine
from src.lora_utils import (
    add_update_to_trainable_params,
    flatten_trainable_params,
    trainable_param_count,
)
from src.metrics import binary_auroc
from src.model import TransformerLoRA, pretrain_base
from src.utils import append_csv_row, set_seed


# --------------------------------------------------------------------------
# Data + partitioning (mirrors run_saturation.py)
# --------------------------------------------------------------------------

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
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    X_train = X[train_idx]
    mean = X_train.reshape(-1, X.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X.shape[-1]).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    def scale(arr):
        return ((arr - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

    return {
        "X_train": scale(X[train_idx]), "y_train": y[train_idx],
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
        props = rng.dirichlet([alpha] * n_clients)
        props = props / props.sum()
        splits = (np.cumsum(props) * len(c_idx)).astype(int)[:-1]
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
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float()),
        batch_size=batch_size,
    )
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


def _build_model(n_vars, seq_len, cfg, device):
    return TransformerLoRA(
        n_vars=n_vars, seq_len=seq_len,
        d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"], lora_rank=cfg["lora_rank"],
        dropout=cfg["dropout"],
    ).to(device)


def _collect_updates(global_model, parts, ds, model_cfg, device, seed, rnd, args):
    """Train one local model per client from `global_model` state and return their
    LoRA update vectors (and a None for empty clients to preserve indexing)."""
    state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    base_vec = flatten_trainable_params(global_model)
    updates = []
    n_vars, seq_len = ds["n_vars"], ds["seq_len"]
    for cid, cidx in enumerate(parts):
        if len(cidx) == 0:
            updates.append(None)
            continue
        local = _build_model(n_vars, seq_len, model_cfg, device)
        local.load_state_dict(state)
        loader = _make_loader(ds["X_train"], ds["y_train"], cidx, 64, seed + rnd * 1000 + cid)
        _train_local(local, loader, args.local_epochs, 3e-4, 1e-2, device)
        upd = flatten_trainable_params(local) - base_vec
        updates.append(upd)
        del local
    return updates


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def run(args):
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    fig_dir = root / "figures"
    fig_dir.mkdir(exist_ok=True)

    direction_csv = results_dir / "direction_comparison.csv"
    randdrop_csv = results_dir / "random_drop.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tasks = [args.task] if args.task != "both" else ["mortality", "sepsis"]

    model_cfg = {"d_model": 128, "n_layers": 6, "n_heads": 4, "lora_rank": 4, "dropout": 0.1}

    for task in tasks:
        print(f"\n{'#'*60}\n# Task: {task}\n{'#'*60}")
        for seed in args.seeds:
            print(f"\n=== task={task} seed={seed} ===")
            run_one(task, seed, args, model_cfg, device, direction_csv, randdrop_csv)

    print("\nGenerating summary tables and plots...")
    summarize_direction(direction_csv)
    summarize_randdrop(randdrop_csv, args.rounds)
    plot_direction(direction_csv, fig_dir / "direction_comparison.png")
    plot_randdrop(randdrop_csv, fig_dir / "random_drop.png", args.rounds)
    print("Done.")


def run_one(task, seed, args, model_cfg, device, direction_csv, randdrop_csv):
    set_seed(seed)
    ds = load_timeseries(args.data_path, task, seed)
    n_vars, seq_len = ds["n_vars"], ds["seq_len"]
    parts = dirichlet_partition(ds["y_train"], args.N, args.alpha_dir, seed)
    print(f"  partitions: {[len(p) for p in parts]}")

    # Pretrain once, then deep-copy the same starting state into all three globals.
    set_seed(seed)
    g_cifl = _build_model(n_vars, seq_len, model_cfg, device)
    n_trainable = trainable_param_count(g_cifl)
    bytes_per_update = n_trainable * 4
    print(f"  trainable params: {n_trainable:,}")

    pretrain_base(g_cifl, ds["X_train"], ds["y_train"],
                  epochs=args.pretrain_epochs, lr=1e-3, batch_size=128, device=device)
    pre_state = {k: v.detach().cpu().clone() for k, v in g_cifl.state_dict().items()}

    g_fa = _build_model(n_vars, seq_len, model_cfg, device); g_fa.load_state_dict(pre_state)
    g_rd = _build_model(n_vars, seq_len, model_cfg, device); g_rd.load_state_dict(pre_state)

    auroc0, _ = _evaluate(g_cifl, ds["X_test"], ds["y_test"], 256, device)
    print(f"  post-pretrain AUROC: {auroc0:.4f}")

    caches = [LoRAPatternCache(args.K, 0.5, 0.5) for _ in range(args.E)]
    comm_fa = comm_cifl = comm_rd = 0

    for rnd in trange(1, args.rounds + 1, desc=f"{task} s={seed}", leave=False):
        # === CI-FL trajectory (anchor for Exp 1 direction comparison) ===
        updates_cifl = _collect_updates(g_cifl, parts, ds, model_cfg, device, seed, rnd, args)
        valid = [u for u in updates_cifl if u is not None]
        n_valid = len(valid)

        forwarded = []
        n_hits = 0
        for cid in range(args.N):
            u = updates_cifl[cid]
            if u is None:
                continue
            edge_id = _client_to_edge(cid, args.N, args.E)
            cache = caches[edge_id]
            slot_idx, best_sim = cache.lookup(u)
            if slot_idx is not None and cache.is_hit(best_sim, args.tau):
                cache.update_on_hit(slot_idx, u, args.ema_alpha, rnd)
                n_hits += 1
            else:
                cache.insert_on_miss(u, rnd)
                forwarded.append(u)
        hit_rate = n_hits / max(1, n_valid)

        mu_fedavg = torch.stack(valid, dim=0).mean(dim=0)
        mu_cifl = torch.stack(forwarded, dim=0).mean(dim=0) if forwarded else None

        # Matched random drop on the SAME N updates (Exp 1)
        n_drop = n_hits
        rng = np.random.default_rng(seed * 100003 + rnd)
        order = np.arange(n_valid)
        rng.shuffle(order)
        kept_idx = order[n_drop:]
        kept_rd = [valid[i] for i in kept_idx]
        mu_randdrop = torch.stack(kept_rd, dim=0).mean(dim=0) if kept_rd else None

        norm_fa = float(mu_fedavg.norm().item())
        eps = 1e-12

        if mu_cifl is None:
            cos_cifl = float("nan")
            norm_err_cifl = float("nan")
        else:
            cos_cifl = cosine(mu_fedavg, mu_cifl)
            norm_err_cifl = float((mu_fedavg - mu_cifl).norm().item() / max(norm_fa, eps))
        if mu_randdrop is None:
            cos_rd = float("nan")
            norm_err_rd = float("nan")
        else:
            cos_rd = cosine(mu_fedavg, mu_randdrop)
            norm_err_rd = float((mu_fedavg - mu_randdrop).norm().item() / max(norm_fa, eps))

        append_csv_row(direction_csv, {
            "task": task, "seed": seed, "round": rnd,
            "cos_cifl": cos_cifl, "cos_randdrop": cos_rd,
            "norm_err_cifl": norm_err_cifl, "norm_err_randdrop": norm_err_rd,
            "hit_rate": hit_rate,
            "n_forwarded": len(forwarded), "n_total": n_valid,
        })

        if mu_cifl is not None:
            add_update_to_trainable_params(g_cifl, mu_cifl)
        comm_cifl += len(forwarded) * bytes_per_update

        # === FedAvg trajectory ===
        updates_fa = _collect_updates(g_fa, parts, ds, model_cfg, device, seed, rnd, args)
        valid_fa = [u for u in updates_fa if u is not None]
        if valid_fa:
            add_update_to_trainable_params(g_fa, torch.stack(valid_fa, dim=0).mean(dim=0))
        comm_fa += len(valid_fa) * bytes_per_update

        # === Random Drop trajectory (matched ratio to CI-FL this round) ===
        updates_rd = _collect_updates(g_rd, parts, ds, model_cfg, device, seed, rnd, args)
        valid_rd = [u for u in updates_rd if u is not None]
        n_rd = len(valid_rd)
        n_rd_drop = int(round(hit_rate * n_rd))
        rng2 = np.random.default_rng(seed * 200003 + rnd)
        order2 = np.arange(n_rd)
        rng2.shuffle(order2)
        kept2_idx = order2[n_rd_drop:]
        kept2 = [valid_rd[i] for i in kept2_idx]
        if kept2:
            add_update_to_trainable_params(g_rd, torch.stack(kept2, dim=0).mean(dim=0))
        comm_rd += len(kept2) * bytes_per_update

        # === Evaluate all three ===
        auroc_fa, _ = _evaluate(g_fa, ds["X_test"], ds["y_test"], 256, device)
        auroc_cifl, _ = _evaluate(g_cifl, ds["X_test"], ds["y_test"], 256, device)
        auroc_rd, _ = _evaluate(g_rd, ds["X_test"], ds["y_test"], 256, device)

        for method, auroc, mb in (
            ("fedavg",   auroc_fa,   comm_fa / 1e6),
            ("cifl",     auroc_cifl, comm_cifl / 1e6),
            ("randdrop", auroc_rd,   comm_rd / 1e6),
        ):
            append_csv_row(randdrop_csv, {
                "task": task, "seed": seed, "round": rnd, "method": method,
                "auroc": auroc, "comm_mb": mb, "hit_rate": hit_rate,
            })

        if rnd % 10 == 0 or rnd == args.rounds:
            print(f"  [r={rnd:3d}] hit={hit_rate:.2f}  AUROC fa={auroc_fa:.3f}  "
                  f"cifl={auroc_cifl:.3f}  rd={auroc_rd:.3f}  "
                  f"comm(MB) fa={comm_fa/1e6:.2f} cifl={comm_cifl/1e6:.2f} rd={comm_rd/1e6:.2f}")


# --------------------------------------------------------------------------
# Summaries + plots
# --------------------------------------------------------------------------

def summarize_direction(csv_path):
    import pandas as pd
    if not Path(csv_path).exists():
        return
    df = pd.read_csv(csv_path)
    if df.empty:
        return
    print("\n" + "=" * 70)
    print("DIRECTION COMPARISON SUMMARY (per-seed mean over rounds, then across seeds)")
    print("=" * 70)
    rows = []
    for task in sorted(df["task"].unique()):
        sub = df[df["task"] == task]
        for method, cos_col, err_col in (
            ("CI-FL vs FedAvg", "cos_cifl", "norm_err_cifl"),
            ("Random Drop vs FedAvg", "cos_randdrop", "norm_err_randdrop"),
        ):
            per_seed_cos = sub.groupby("seed")[cos_col].mean()
            per_seed_err = sub.groupby("seed")[err_col].mean()
            rows.append((task, method,
                         per_seed_cos.mean(), per_seed_cos.std(),
                         per_seed_err.mean(), per_seed_err.std()))
    hdr = f"{'Task':<10} {'Method':<24} {'CosSim':>18} {'Rel.L2 Err':>18}"
    print(hdr)
    print("-" * len(hdr))
    for task, method, cm, cs, em, es in rows:
        print(f"{task:<10} {method:<24} {cm:>10.4f} ± {cs:<5.4f}  {em:>10.4f} ± {es:<5.4f}")


def summarize_randdrop(csv_path, T):
    import pandas as pd
    if not Path(csv_path).exists():
        return
    df = pd.read_csv(csv_path)
    if df.empty:
        return
    print("\n" + "=" * 70)
    print(f"RANDOM DROP MATCHED BASELINE (T={T}, 5-seed mean ± std)")
    print("=" * 70)
    final = df[df["round"] == T]
    if final.empty:
        print(f"(no rows at round={T})")
        return
    summary = {}
    for task in sorted(final["task"].unique()):
        summary[task] = {}
        for method in ("fedavg", "randdrop", "cifl"):
            sub = final[(final["task"] == task) & (final["method"] == method)]
            if sub.empty:
                continue
            summary[task][method] = {
                "auroc_mean": sub["auroc"].mean(),
                "auroc_std": sub["auroc"].std(),
                "comm_mean": sub["comm_mb"].mean(),
                "aurocs": sub.set_index("seed")["auroc"].sort_index(),
            }

    # print table
    tasks = sorted(summary.keys())
    method_label = {"fedavg": "FedAvg", "randdrop": "Random Drop", "cifl": "CI-FL"}
    hdr = f"{'Method':<14}" + "".join(f"{t.capitalize() + ' AUROC':>22}" for t in tasks) + f"{'Comm (MB)':>14}"
    print(hdr)
    print("-" * len(hdr))
    for method in ("fedavg", "randdrop", "cifl"):
        row = f"{method_label[method]:<14}"
        comm_vals = []
        for task in tasks:
            if method in summary[task]:
                m = summary[task][method]
                row += f"  {m['auroc_mean']:>10.4f} ± {m['auroc_std']:<6.4f}"
                comm_vals.append(m["comm_mean"])
            else:
                row += f"  {'--':>20}"
        row += f"  {np.mean(comm_vals):>10.2f}" if comm_vals else f"  {'--':>10}"
        print(row)

    # paired t-test CI-FL vs RandDrop
    try:
        from scipy import stats as sps
    except ImportError:
        print("\n(scipy not installed — skipping paired t-test)")
        return
    print("\nPaired t-test (CI-FL vs Random Drop, 5 seeds):")
    for task in tasks:
        if "cifl" not in summary[task] or "randdrop" not in summary[task]:
            continue
        a = summary[task]["cifl"]["aurocs"]
        b = summary[task]["randdrop"]["aurocs"]
        common = a.index.intersection(b.index)
        if len(common) < 2:
            print(f"  {task}: not enough paired seeds")
            continue
        a_vals = a.loc[common].values
        b_vals = b.loc[common].values
        t, p = sps.ttest_rel(a_vals, b_vals)
        diff = float(np.mean(a_vals - b_vals))
        print(f"  {task:<12} Δ(CI-FL − RD)={diff:+.4f}  t={t:.3f}  p={p:.4f}  (n={len(common)})")


def plot_direction(csv_path, out_path):
    import pandas as pd
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available")
        return
    if not Path(csv_path).exists():
        return
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    tasks = ["mortality", "sepsis"]
    tasks = [t for t in tasks if t in df["task"].unique()]
    nrows = len(tasks)
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 4 * nrows), squeeze=False)

    for i, task in enumerate(tasks):
        sub = df[df["task"] == task]
        grouped = sub.groupby("round")
        rounds = sorted(sub["round"].unique())

        # left: cosine similarity over rounds
        ax = axes[i, 0]
        for col, label, color in (
            ("cos_cifl", "CI-FL vs FedAvg", "tab:blue"),
            ("cos_randdrop", "Random Drop vs FedAvg", "tab:orange"),
        ):
            means = [grouped.get_group(r)[col].mean() for r in rounds]
            stds = [grouped.get_group(r)[col].std() for r in rounds]
            means_a = np.array(means)
            stds_a = np.array([0.0 if np.isnan(s) else s for s in stds])
            ax.plot(rounds, means_a, label=label, color=color, linewidth=1.5)
            ax.fill_between(rounds, means_a - stds_a, means_a + stds_a, alpha=0.2, color=color)
        ax.set_xlabel("Round")
        ax.set_ylabel("Cosine similarity to μ_FedAvg")
        ax.set_title(f"{task.capitalize()} — direction alignment")
        ax.set_ylim(-0.1, 1.05)
        ax.legend()

        # right: relative L2 error
        ax = axes[i, 1]
        for col, label, color in (
            ("norm_err_cifl", "CI-FL vs FedAvg", "tab:blue"),
            ("norm_err_randdrop", "Random Drop vs FedAvg", "tab:orange"),
        ):
            means = [grouped.get_group(r)[col].mean() for r in rounds]
            stds = [grouped.get_group(r)[col].std() for r in rounds]
            means_a = np.array(means)
            stds_a = np.array([0.0 if np.isnan(s) else s for s in stds])
            ax.plot(rounds, means_a, label=label, color=color, linewidth=1.5)
            ax.fill_between(rounds, means_a - stds_a, means_a + stds_a, alpha=0.2, color=color)
        ax.set_xlabel("Round")
        ax.set_ylabel("‖μ_FedAvg − μ‖ / ‖μ_FedAvg‖")
        ax.set_title(f"{task.capitalize()} — magnitude error")
        ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_randdrop(csv_path, out_path, T):
    import pandas as pd
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available")
        return
    if not Path(csv_path).exists():
        return
    df = pd.read_csv(csv_path)
    if df.empty:
        return
    final = df[df["round"] == T]
    if final.empty:
        return

    tasks = ["mortality", "sepsis"]
    tasks = [t for t in tasks if t in final["task"].unique()]
    methods = ["fedavg", "randdrop", "cifl"]
    labels = {"fedavg": "FedAvg", "randdrop": "Random Drop", "cifl": "CI-FL"}
    colors = {"fedavg": "tab:gray", "randdrop": "tab:orange", "cifl": "tab:blue"}

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(tasks))
    width = 0.25
    for j, method in enumerate(methods):
        means, stds = [], []
        for task in tasks:
            sub = final[(final["task"] == task) & (final["method"] == method)]
            means.append(sub["auroc"].mean() if not sub.empty else 0.0)
            stds.append(sub["auroc"].std() if not sub.empty else 0.0)
        ax.bar(x + (j - 1) * width, means, width, yerr=stds, capsize=4,
               label=labels[method], color=colors[method])

    ax.set_xticks(x)
    ax.set_xticklabels([t.capitalize() for t in tasks])
    ax.set_ylabel(f"AUROC at T={T}")
    ax.set_title("Random-drop matched baseline (5 seeds, mean ± std)")
    ax.legend()
    ax.set_ylim(bottom=max(0.0, min(final["auroc"].min() - 0.05, 0.5)))
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="processed/mimic_iv_timeseries_48h.npz")
    parser.add_argument("--task", default="both", choices=["mortality", "sepsis", "both"])
    parser.add_argument("--N", type=int, default=6)
    parser.add_argument("--E", type=int, default=2)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--ema_alpha", type=float, default=0.3)
    parser.add_argument("--alpha_dir", type=float, default=0.5)
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1000])
    parser.add_argument("--pretrain_epochs", type=int, default=10)
    args = parser.parse_args()
    run(args)
