"""
CI-FL + FedPAQ Hybrid Experiment.

Novel contribution: Combines selective forwarding (CI-FL) with quantization (FedPAQ).
Cache-miss updates are quantized BEFORE being sent to the central server.

Expected result:
- CI-FL alone: ~69% communication savings
- FedPAQ alone: ~90% communication savings
- CI-FL + FedPAQ (s=8): >95% savings with comparable AUROC

This demonstrates the two methods are ORTHOGONAL and can be combined.
Addresses reviewer concern about novelty differentiation.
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
from src.fl.communication import LoRAUpdate
from src.fl.baselines.fedpaq import quantize_lora_state, fedpaq_size_bytes

NUM_ROUNDS = 50
EVAL_INTERVAL = 5
SEEDS = [42, 123, 456]
TASKS = ["mortality", "sepsis"]
TAU = 0.15
QUANT_LEVELS_LIST = [8, 16]  # sweet spot from FedPAQ results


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


def make_lora(base, config):
    lc = config["lora"]
    return LoRAModel(base, LoRAConfig(
        r=lc["r"], alpha=lc["alpha"], dropout=lc["dropout"],
        target_modules=lc["target_modules"]))


def make_fl_clients(config, tensors, labels, cmeta):
    fc = config["fl"]
    clients, test_loaders = {}, {}
    for cname, info in cmeta["clients"].items():
        bm = make_model(config)
        lm = make_lora(bm, config)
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


def run_cifl_fedpaq_hybrid(config, tensors, labels, cmeta, tau=0.15, num_levels=8):
    """
    CI-FL with FedPAQ quantization on cache-miss updates.
    """
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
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

    # Track effective communication (quantized size for cache misses)
    effective_comm_bytes = 0
    history = {"round": [], "auroc": [], "cache_hit_rate": [], "raw_comm_mb": [], "effective_comm_mb": []}

    for r in range(NUM_ROUNDS):
        gs = central.get_global_state()
        if gs is not None:
            for c in clients.values():
                c.apply_update(gs)

        hits = 0
        for cid, client in clients.items():
            update = client.train(r)
            result = edge_servers[client_to_edge[cid]].receive_update(update)
            if result.hit:
                hits += 1

        # Get miss updates from edges, quantize them, and forward to central
        for es in edge_servers.values():
            miss_updates = es.get_updates_for_central()
            if miss_updates:
                # Quantize the miss updates before forwarding
                quantized_updates = []
                for mu in miss_updates:
                    q_state = quantize_lora_state(mu.lora_state, num_levels)
                    q_update = LoRAUpdate(
                        client_id=mu.client_id, round_num=mu.round_num,
                        lora_state=q_state, delta_vector=mu.delta_vector,
                        num_samples=mu.num_samples, metadata=mu.metadata)
                    quantized_updates.append(q_update)
                    # Count effective (quantized) bytes
                    effective_comm_bytes += fedpaq_size_bytes(mu.lora_state, num_levels)
                central.receive_updates(quantized_updates)

        central.aggregate()
        gs = central.get_global_state()
        if gs is not None:
            for es in edge_servers.values():
                es.apply_global_update(gs)
        for es in edge_servers.values():
            es.end_round()

        hit_rate = hits / len(clients)
        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)

        history["round"].append(r + 1)
        history["auroc"].append(auroc)
        history["cache_hit_rate"].append(hit_rate)
        raw_comm = central.get_communication_stats()["total_mb_received"]
        history["raw_comm_mb"].append(raw_comm)
        history["effective_comm_mb"].append(effective_comm_bytes / (1024 * 1024))

    gm = evaluate_auroc(clients, test_loaders)
    raw_comm = central.get_communication_stats()["total_mb_received"]

    return {
        "final_metrics": gm,
        "raw_comm_mb": raw_comm,  # Cache-forwarded bytes as float32
        "effective_comm_mb": effective_comm_bytes / (1024 * 1024),  # With quantization
        "history": history,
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
        print(f"CI-FL + FedPAQ HYBRID: {task.upper()}")
        print(f"{'='*60}")

        tensors, labels, cmeta = load_data(task)
        task_results = {}

        for s in QUANT_LEVELS_LIST:
            print(f"\n  tau={TAU}, quant_levels={s}")
            seed_results = []
            for seed in SEEDS:
                set_seed(seed)
                t0 = time.time()
                r = run_cifl_fedpaq_hybrid(config, tensors, labels, cmeta, tau=TAU, num_levels=s)
                elapsed = (time.time() - t0) / 60
                auroc = r["final_metrics"].get("auroc", 0)
                f1 = r["final_metrics"].get("f1", 0)
                seed_results.append({
                    "seed": seed, "auroc": auroc, "f1": f1,
                    "raw_comm_mb": r["raw_comm_mb"],
                    "effective_comm_mb": r["effective_comm_mb"],
                    "elapsed_min": elapsed,
                })
                print(f"    [s={s}] seed={seed}: AUROC={auroc:.4f}, F1={f1:.4f}, "
                      f"Raw={r['raw_comm_mb']:.3f}MB, Effective={r['effective_comm_mb']:.3f}MB, "
                      f"Time={elapsed:.1f}min")

            aurocs = [x["auroc"] for x in seed_results]
            effs = [x["effective_comm_mb"] for x in seed_results]
            task_results[f"s_{s}"] = {
                "seeds": seed_results,
                "auroc_mean": float(np.mean(aurocs)),
                "auroc_std": float(np.std(aurocs)),
                "f1_mean": float(np.mean([x["f1"] for x in seed_results])),
                "effective_comm_mean": float(np.mean(effs)),
            }
            print(f"    [s={s}] AUROC: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}, "
                  f"Effective Comm: {np.mean(effs):.3f}MB")

        all_results[task] = task_results

    # Summary
    print(f"\n{'='*60}")
    print(f"CI-FL + FedPAQ HYBRID SUMMARY")
    print(f"{'='*60}")
    print(f"\nReference points:")
    print(f"  FedAvg Mortality: 0.8149 +/- 0.0047 @ 14.06MB")
    print(f"  CI-FL (tau=0.15) Mortality: 0.8054 +/- 0.0095 @ 4.39MB (69% savings)")
    print(f"  FedPAQ s=8 Mortality: 0.8145 +/- 0.0068 @ 1.37MB (90% savings)")
    print()
    for task in TASKS:
        print(f"  {task.upper()}:")
        print(f"  {'Config':<20} {'AUROC':>18} {'Comm(MB)':>12} {'Savings':>10}")
        print(f"  {'-'*62}")
        for s in QUANT_LEVELS_LIST:
            r = all_results[task][f"s_{s}"]
            savings = (1 - r['effective_comm_mean'] / 14.06) * 100
            print(f"  tau=0.15 + s={s:<8} {r['auroc_mean']:.4f} +/- {r['auroc_std']:.4f}  "
                  f"{r['effective_comm_mean']:>12.3f} {savings:>9.1f}%")

    save_results(all_results, "results/cifl_fedpaq_hybrid_results.json")
    print(f"\nResults saved to results/cifl_fedpaq_hybrid_results.json")


if __name__ == "__main__":
    main()
