"""
Long-term convergence analysis: 100 rounds.
CI-FL(tau=0.15) vs FedAvg vs Local Only on Mortality + Sepsis.
Checks if performance is maintained beyond 50 rounds.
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
from src.fl.communication import LoRAUpdate, aggregate_lora_states

NUM_ROUNDS = 100
EVAL_INTERVAL = 5
TASKS = ["mortality", "sepsis"]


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


def run_cifl_100(config, tensors, labels, cmeta, tau=0.15):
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

    history = {"round": [], "auroc": [], "cache_hit_rate": [], "comm_mb": []}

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

        for es in edge_servers.values():
            miss_updates = es.get_updates_for_central()
            if miss_updates:
                central.receive_updates(miss_updates)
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
            comm = central.get_communication_stats()
            print(f"    [CI-FL] Round {r+1}/{NUM_ROUNDS}: AUROC={auroc:.4f}, HitRate={hit_rate:.2f}, Comm={comm['total_mb_received']:.3f}MB")

        history["round"].append(r + 1)
        history["auroc"].append(auroc)
        history["cache_hit_rate"].append(hit_rate)
        history["comm_mb"].append(central.get_communication_stats()["total_mb_received"])

    gm = evaluate_auroc(clients, test_loaders)
    comm = central.get_communication_stats()
    return {"final_metrics": gm, "final_comm_mb": comm["total_mb_received"], "history": history}


def run_fedavg_100(config, tensors, labels, cmeta):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    global_state = None
    comm_bytes = 0
    history = {"round": [], "auroc": []}

    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        updates = []
        for cid, client in clients.items():
            update = client.train(r)
            updates.append(update)
            comm_bytes += update.size_bytes()
        global_state = aggregate_lora_states(updates)

        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            print(f"    [FedAvg] Round {r+1}/{NUM_ROUNDS}: AUROC={auroc:.4f}")

        history["round"].append(r + 1)
        history["auroc"].append(auroc)

    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": comm_bytes / (1024*1024), "history": history}


def run_local_100(config, tensors, labels, cmeta):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    history = {"round": [], "auroc": []}

    for r in range(NUM_ROUNDS):
        for cid, client in clients.items():
            client.train(r)
        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            print(f"    [Local] Round {r+1}/{NUM_ROUNDS}: AUROC={auroc:.4f}")

        history["round"].append(r + 1)
        history["auroc"].append(auroc)

    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": 0, "history": history}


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
        print(f"100-ROUND CONVERGENCE: {task.upper()}")
        print(f"{'='*60}")

        tensors, labels, cmeta = load_data(task)
        task_results = {}

        # CI-FL (tau=0.15)
        print(f"\n  [1/3] CI-FL (tau=0.15, 100 rounds)")
        set_seed(42)
        t0 = time.time()
        task_results["cifl"] = run_cifl_100(config, tensors, labels, cmeta, tau=0.15)
        elapsed = (time.time() - t0) / 60
        print(f"  CI-FL done: AUROC={task_results['cifl']['final_metrics'].get('auroc',0):.4f}, Time={elapsed:.1f}min")

        # FedAvg
        print(f"\n  [2/3] FedAvg (100 rounds)")
        set_seed(42)
        t0 = time.time()
        task_results["fedavg"] = run_fedavg_100(config, tensors, labels, cmeta)
        elapsed = (time.time() - t0) / 60
        print(f"  FedAvg done: AUROC={task_results['fedavg']['final_metrics'].get('auroc',0):.4f}, Time={elapsed:.1f}min")

        # Local Only
        print(f"\n  [3/3] Local Only (100 rounds)")
        set_seed(42)
        t0 = time.time()
        task_results["local_only"] = run_local_100(config, tensors, labels, cmeta)
        elapsed = (time.time() - t0) / 60
        print(f"  Local done: AUROC={task_results['local_only']['final_metrics'].get('auroc',0):.4f}, Time={elapsed:.1f}min")

        all_results[task] = task_results

        # Summary
        print(f"\n{'='*60}")
        print(f"100-ROUND SUMMARY - {task.upper()}")
        print(f"{'='*60}")
        for mname in ["cifl", "fedavg", "local_only"]:
            r = task_results[mname]
            print(f"  {mname:<12}: AUROC={r['final_metrics'].get('auroc',0):.4f}, Comm={r['final_comm_mb']:.3f}MB")

        # Show AUROC at 50 vs 100 rounds
        print(f"\n  AUROC at round 50 vs 100:")
        for mname in ["cifl", "fedavg", "local_only"]:
            h = task_results[mname]["history"]
            aurocs = h["auroc"]
            rounds = h["round"]
            a50 = next((a for r, a in zip(rounds, aurocs) if r == 50), 0)
            a100 = next((a for r, a in zip(rounds, aurocs) if r == 100), 0)
            diff = a100 - a50
            print(f"  {mname:<12}: R50={a50:.4f}, R100={a100:.4f}, diff={diff:+.4f}")

    save_results(all_results, "results/100rounds_results.json")
    print(f"\n\nAll results saved to results/100rounds_results.json")


if __name__ == "__main__":
    main()
