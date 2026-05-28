"""
LoRA Rank Sensitivity Analysis.
Tests r = {2, 4, 8, 16} for CI-FL (tau=0.15) on Mortality + Sepsis.
Multi-seed (42, 123, 456).

Purpose:
- Ablation showing CI-FL robust to LoRA capacity choice
- Addresses Limitation #7 in CI-FL_PAPER_SUMMARY
- Standard ablation for LoRA-based methods
"""

import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, average_precision_score

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.models.clinical_transformer import ClinicalTransformer
from src.models.lora_wrapper import LoRAModel, LoRAConfig
from src.data.dataset import create_client_dataloader
from src.fl.client import FLClient
from src.fl.edge_server import EdgeServer
from src.fl.central_server import CentralServer

NUM_ROUNDS = 50
EVAL_INTERVAL = 5
SEEDS = [42, 123, 456]
TASKS = ["mortality", "sepsis"]
RANKS = [2, 4, 8, 16]
TAU = 0.15


def load_data(task):
    data = np.load("data/processed/feature_tensors.npz")
    tensors = {int(k): v for k, v in data.items()}
    labels = pd.read_parquet(f"data/processed/labels/{task}.parquet")
    with open("data/processed/clients/client_metadata.pkl", "rb") as f:
        cmeta = pickle.load(f)
    return tensors, labels, cmeta


def make_model(config):
    mc = config["model"]
    return ClinicalTransformer(
        d_input=mc["d_input"], d_model=mc["d_model"], n_layers=mc["n_layers"],
        n_heads=mc["n_heads"], d_ff=mc["d_ff"], dropout=mc["dropout"],
        max_seq_len=mc["max_seq_len"])


def make_lora_rank(base, config, r):
    lc = config["lora"]
    # Scale alpha with rank to maintain scaling ratio
    alpha = r * 4  # keeps alpha/r = 4 (same as default r=4, alpha=16)
    return LoRAModel(base, LoRAConfig(
        r=r, alpha=alpha, dropout=lc["dropout"],
        target_modules=lc["target_modules"]))


def make_fl_clients(config, tensors, labels, cmeta, rank):
    fc = config["fl"]
    clients, test_loaders = {}, {}
    for cname, info in cmeta["clients"].items():
        bm = make_model(config)
        lm = make_lora_rank(bm, config, rank)
        trl = create_client_dataloader(info["train_ids"], tensors, labels, batch_size=fc["local_batch_size"])
        vl = create_client_dataloader(info["val_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        test_loaders[cname] = create_client_dataloader(info["test_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        clients[cname] = FLClient(
            client_id=cname, model=lm, train_loader=trl, val_loader=vl,
            lr=fc["local_lr"], local_epochs=fc["local_epochs"], device="cuda")
    return clients, test_loaders


def evaluate_auroc(clients, test_loaders):
    all_probs, all_labels = [], []
    for cid, client in clients.items():
        client.model.eval()
        client.model.to("cuda")
        with torch.no_grad():
            for x, y in test_loaders[cid]:
                x = x.to("cuda")
                logits = client.model(x).squeeze(-1)
                all_probs.extend(torch.sigmoid(logits).cpu().numpy())
                all_labels.extend(y.numpy())
    yt, yp = np.array(all_labels), np.array(all_probs)
    ypr = (yp >= 0.5).astype(int)
    if len(np.unique(yt)) > 1:
        return {
            "auroc": roc_auc_score(yt, yp),
            "auprc": average_precision_score(yt, yp),
            "f1": f1_score(yt, ypr, zero_division=0),
            "accuracy": accuracy_score(yt, ypr),
        }
    return {}


def count_lora_params(client):
    """Count trainable LoRA parameters."""
    return sum(p.numel() for p in client.model.lora_parameters())


def run_cifl_with_rank(config, tensors, labels, cmeta, rank, tau=0.15):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta, rank)
    cc = config["cache"]
    cache_cfg = {
        "capacity": cc["capacity"], "similarity_threshold": tau,
        "ema_alpha": cc["ema_alpha"], "eviction_age_weight": cc["eviction_age_weight"],
        "eviction_novelty_weight": cc["eviction_novelty_weight"],
        "sync_interval": cc["sync_interval"], "novelty_threshold": cc["novelty_threshold"],
        "distance_metric": cc["distance_metric"],
    }
    edge_servers = {}
    for ei in config["edge_servers"]:
        matching = [c for c in ei.get("clients", []) if c in clients]
        if matching:
            edge_servers[ei["name"]] = EdgeServer(name=ei["name"], client_ids=matching, cache_config=cache_cfg)
    central = CentralServer()
    client_to_edge = {}
    for ename, es in edge_servers.items():
        for cid in es.client_ids:
            client_to_edge[cid] = ename

    n_lora_params = count_lora_params(next(iter(clients.values())))

    for r in range(NUM_ROUNDS):
        gs = central.get_global_state()
        if gs is not None:
            for c in clients.values():
                c.apply_update(gs)
        for cid, client in clients.items():
            update = client.train(r)
            edge_servers[client_to_edge[cid]].receive_update(update)
        for es in edge_servers.values():
            miss = es.get_updates_for_central()
            if miss:
                central.receive_updates(miss)
        central.aggregate()
        gs = central.get_global_state()
        if gs is not None:
            for es in edge_servers.values():
                es.apply_global_update(gs)
        for es in edge_servers.values():
            es.end_round()

    gm = evaluate_auroc(clients, test_loaders)
    comm = central.get_communication_stats()
    return {
        "final_metrics": gm,
        "final_comm_mb": comm["total_mb_received"],
        "lora_params": n_lora_params,
    }


def save_results(results, path):
    def convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, dict): return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list): return [convert(v) for v in obj]
        return obj
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(convert(results), f, indent=2)


def main():
    config = load_config("configs/default.yaml")
    all_results = {}

    for task in TASKS:
        print(f"\n{'='*60}")
        print(f"LoRA RANK SENSITIVITY: {task.upper()}")
        print(f"{'='*60}")

        tensors, labels, cmeta = load_data(task)
        task_results = {}

        for rank in RANKS:
            print(f"\n  RANK r = {rank}")
            seed_results = []
            for seed in SEEDS:
                set_seed(seed)
                t0 = time.time()
                r = run_cifl_with_rank(config, tensors, labels, cmeta, rank=rank, tau=TAU)
                elapsed = (time.time() - t0) / 60
                auroc = r["final_metrics"].get("auroc", 0)
                f1 = r["final_metrics"].get("f1", 0)
                seed_results.append({
                    "seed": seed, "auroc": auroc, "f1": f1,
                    "comm_mb": r["final_comm_mb"],
                    "lora_params": r["lora_params"],
                    "elapsed_min": elapsed,
                })
                print(f"    [r={rank}] seed={seed}: AUROC={auroc:.4f}, F1={f1:.4f}, "
                      f"LoRA_params={r['lora_params']}, Comm={r['final_comm_mb']:.3f}MB, "
                      f"Time={elapsed:.1f}min")

            aurocs = [s["auroc"] for s in seed_results]
            task_results[f"r_{rank}"] = {
                "seeds": seed_results,
                "auroc_mean": float(np.mean(aurocs)),
                "auroc_std": float(np.std(aurocs)),
                "f1_mean": float(np.mean([s["f1"] for s in seed_results])),
                "comm_mean": float(np.mean([s["comm_mb"] for s in seed_results])),
                "lora_params": seed_results[0]["lora_params"],
            }
            print(f"    [r={rank}] AUROC: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}")

        all_results[task] = task_results

    # Summary
    print(f"\n{'='*60}")
    print(f"LoRA RANK SENSITIVITY SUMMARY")
    print(f"{'='*60}")
    for task in TASKS:
        print(f"\n  {task.upper()}:")
        print(f"  {'Rank':<6} {'LoRA Params':>12} {'AUROC':>18} {'Comm(MB)':>10}")
        print(f"  {'-'*52}")
        for rank in RANKS:
            r = all_results[task][f"r_{rank}"]
            print(f"  r={rank:<4} {r['lora_params']:>12} "
                  f"{r['auroc_mean']:.4f} +/- {r['auroc_std']:.4f}  {r['comm_mean']:>10.3f}")

    save_results(all_results, "results/lora_rank_sensitivity_results.json")
    print(f"\nResults saved to results/lora_rank_sensitivity_results.json")


if __name__ == "__main__":
    main()
