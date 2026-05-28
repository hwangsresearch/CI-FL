"""
τ sensitivity experiment - Sepsis task only (Mortality already completed).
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
from src.fl.communication import aggregate_lora_states

NUM_ROUNDS = 50
EVAL_INTERVAL = 5
TAU_VALUES = [0.01, 0.05, 0.1, 0.15, 0.2]


def load_data(task):
    data = np.load("data/processed/feature_tensors.npz")
    tensors = {int(k): v for k, v in data.items()}
    labels = pd.read_parquet(f"data/processed/labels/{task}.parquet")
    with open("data/processed/clients/client_metadata.pkl", "rb") as f:
        cmeta = pickle.load(f)
    return tensors, labels, cmeta


def make_clients(config, tensors, labels, cmeta):
    mc, lc, fc = config["model"], config["lora"], config["fl"]
    clients, test_loaders = {}, {}
    for cname, info in cmeta["clients"].items():
        bm = ClinicalTransformer(d_input=mc["d_input"], d_model=mc["d_model"],
            n_layers=mc["n_layers"], n_heads=mc["n_heads"], d_ff=mc["d_ff"],
            dropout=mc["dropout"], max_seq_len=mc["max_seq_len"])
        lm = LoRAModel(bm, LoRAConfig(r=lc["r"], alpha=lc["alpha"],
            dropout=lc["dropout"], target_modules=lc["target_modules"]))
        trl = create_client_dataloader(info["train_ids"], tensors, labels, batch_size=fc["local_batch_size"])
        vl = create_client_dataloader(info["val_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        test_loaders[cname] = create_client_dataloader(info["test_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        clients[cname] = FLClient(client_id=cname, model=lm, train_loader=trl, val_loader=vl,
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
    y_true, y_prob = np.array(all_labels), np.array(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)
    if len(np.unique(y_true)) > 1:
        return {
            "auroc": roc_auc_score(y_true, y_prob),
            "auprc": average_precision_score(y_true, y_prob),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
        }
    return {}


def run_fedavg(config, tensors, labels, cmeta):
    clients, test_loaders = make_clients(config, tensors, labels, cmeta)
    global_state = None
    comm_bytes = 0
    history = {"round": [], "auroc": [], "train_loss": []}
    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        updates, losses = [], []
        for cid, client in clients.items():
            update = client.train(r)
            updates.append(update)
            comm_bytes += update.size_bytes()
            losses.append(update.metadata.get("train_loss", 0))
        global_state = aggregate_lora_states(updates)
        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            print(f"    [sepsis/FedAvg] Round {r+1}: AUROC={auroc:.4f}")
        history["round"].append(r + 1)
        history["auroc"].append(auroc)
        history["train_loss"].append(sum(losses)/len(losses))
    gm = evaluate_auroc(clients, test_loaders)
    return {**history, "final_metrics": gm, "comm_mb": comm_bytes / (1024*1024)}


def run_cifl_with_tau(config, tensors, labels, cmeta, tau):
    clients, test_loaders = make_clients(config, tensors, labels, cmeta)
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

    history = {"round": [], "auroc": [], "train_loss": [], "cache_hit_rate": [], "comm_mb": []}
    for r in range(NUM_ROUNDS):
        global_state = central.get_global_state()
        if global_state is not None:
            for client in clients.values():
                client.apply_update(global_state)
        round_hits, losses = 0, []
        for cid, client in clients.items():
            update = client.train(r)
            losses.append(update.metadata.get("train_loss", 0))
            result = edge_servers[client_to_edge[cid]].receive_update(update)
            if result.hit:
                round_hits += 1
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

        hit_rate = round_hits / len(clients)
        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            comm = central.get_communication_stats()
            print(f"    [sepsis/CI-FL tau={tau}] Round {r+1}: "
                  f"AUROC={auroc:.4f}, HitRate={hit_rate:.2f}, Comm={comm['total_mb_received']:.3f}MB")
        history["round"].append(r + 1)
        history["auroc"].append(auroc)
        history["train_loss"].append(sum(losses)/len(losses))
        history["cache_hit_rate"].append(hit_rate)
        history["comm_mb"].append(central.get_communication_stats()["total_mb_received"])

    gm = evaluate_auroc(clients, test_loaders)
    comm = central.get_communication_stats()
    cache_stats = {en: es.cache.get_stats() for en, es in edge_servers.items()}
    return {**history, "final_metrics": gm, "final_comm_mb": comm["total_mb_received"],
            "final_cache_stats": cache_stats, "tau": tau}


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
    task = "sepsis"
    print(f"{'='*60}")
    print(f"TAU SENSITIVITY - SEPSIS ONLY")
    print(f"{'='*60}")

    tensors, labels, cmeta = load_data(task)
    print(f"Data: {len(tensors)} stays, Positive rate: {labels['label'].mean():.3f}")

    results = {"tau_experiments": {}}

    # FedAvg baseline
    print(f"\n  --- FedAvg (baseline) ---")
    set_seed(42)
    fa = run_fedavg(config, tensors, labels, cmeta)
    results["fedavg"] = fa
    print(f"  FedAvg FINAL: AUROC={fa['final_metrics'].get('auroc',0):.4f}, Comm={fa['comm_mb']:.3f}MB")

    for tau in TAU_VALUES:
        print(f"\n  --- CI-FL tau={tau} ---")
        set_seed(42)
        t0 = time.time()
        r = run_cifl_with_tau(config, tensors, labels, cmeta, tau)
        r["elapsed_min"] = (time.time() - t0) / 60
        results["tau_experiments"][str(tau)] = r
        fm = r["final_metrics"]
        print(f"  tau={tau} FINAL: AUROC={fm.get('auroc',0):.4f}, F1={fm.get('f1',0):.4f}, "
              f"Comm={r['final_comm_mb']:.3f}MB, Time={r['elapsed_min']:.1f}min")

    # Print table
    print(f"\n{'='*60}")
    print(f"TAU SENSITIVITY - SEPSIS")
    print(f"{'='*60}")
    print(f"{'tau':<8} {'AUROC':>8} {'F1':>8} {'Comm(MB)':>10} {'Savings':>10}")
    print("-" * 50)
    fa_comm = fa["comm_mb"]
    print(f"{'FedAvg':<8} {fa['final_metrics'].get('auroc',0):>8.4f} "
          f"{fa['final_metrics'].get('f1',0):>8.4f} {fa_comm:>10.3f} {'-':>10}")
    for tau in TAU_VALUES:
        r = results["tau_experiments"][str(tau)]
        fm = r["final_metrics"]
        savings = (1 - r["final_comm_mb"] / fa_comm) * 100 if fa_comm > 0 else 0
        print(f"{'t='+str(tau):<8} {fm.get('auroc',0):>8.4f} {fm.get('f1',0):>8.4f} "
              f"{r['final_comm_mb']:>10.3f} {savings:>9.1f}%")

    save_results(results, "results/tau_sepsis_results.json")
    print(f"\nSaved to results/tau_sepsis_results.json")


if __name__ == "__main__":
    main()
