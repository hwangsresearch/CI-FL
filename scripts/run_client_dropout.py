"""
Client Dropout Robustness.

Simulates realistic FL scenario where some clients drop out each round
(network failure, client unavailability).

Tests dropout rates: 0% (baseline), 10%, 20%, 30%.
CI-FL (tau=0.15) vs FedAvg.
Single seed (42), Mortality task.

Purpose:
- Addresses realistic deployment concerns
- Shows robustness to partial client participation
- Novel scenario not covered in original experiments
"""

import sys, json, time, random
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
SEED = 42
TASK = "mortality"
DROPOUT_RATES = [0.0, 0.1, 0.2, 0.3]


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
            "f1": f1_score(yt, ypr, zero_division=0),
        }
    return {}


def select_participants(client_ids, dropout_rate, rng):
    """Randomly drop clients for the current round."""
    n_drop = int(len(client_ids) * dropout_rate)
    if n_drop == 0:
        return list(client_ids)
    dropped = rng.sample(list(client_ids), n_drop)
    return [c for c in client_ids if c not in dropped]


def run_cifl_dropout(config, tensors, labels, cmeta, dropout_rate, tau=0.15):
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

    rng = random.Random(SEED)
    all_client_ids = list(clients.keys())

    for r in range(NUM_ROUNDS):
        gs = central.get_global_state()
        if gs is not None:
            for c in clients.values():
                c.apply_update(gs)

        # Select participants for this round
        participants = select_participants(all_client_ids, dropout_rate, rng)

        for cid in participants:
            update = clients[cid].train(r)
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
    return {"final_metrics": gm, "final_comm_mb": comm["total_mb_received"]}


def run_fedavg_dropout(config, tensors, labels, cmeta, dropout_rate):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    global_state = None
    comm_bytes = 0
    rng = random.Random(SEED)
    all_client_ids = list(clients.keys())

    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        participants = select_participants(all_client_ids, dropout_rate, rng)
        updates = []
        for cid in participants:
            update = clients[cid].train(r)
            updates.append(update)
            comm_bytes += update.size_bytes()
        if updates:
            global_state = aggregate_lora_states(updates)

    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": comm_bytes / (1024*1024)}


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
    tensors, labels, cmeta = load_data(TASK)
    results = {}

    print(f"\n{'='*60}")
    print(f"CLIENT DROPOUT ROBUSTNESS ({TASK.upper()})")
    print(f"{'='*60}")

    for rate in DROPOUT_RATES:
        print(f"\n  Dropout rate = {rate*100:.0f}%")

        # CI-FL
        set_seed(SEED)
        t0 = time.time()
        cifl_r = run_cifl_dropout(config, tensors, labels, cmeta, dropout_rate=rate)
        cifl_elapsed = (time.time() - t0) / 60
        print(f"    CI-FL: AUROC={cifl_r['final_metrics'].get('auroc',0):.4f}, "
              f"Comm={cifl_r['final_comm_mb']:.3f}MB, Time={cifl_elapsed:.1f}min")

        # FedAvg
        set_seed(SEED)
        t0 = time.time()
        fa_r = run_fedavg_dropout(config, tensors, labels, cmeta, dropout_rate=rate)
        fa_elapsed = (time.time() - t0) / 60
        print(f"    FedAvg: AUROC={fa_r['final_metrics'].get('auroc',0):.4f}, "
              f"Comm={fa_r['final_comm_mb']:.3f}MB, Time={fa_elapsed:.1f}min")

        results[f"dropout_{rate}"] = {
            "dropout_rate": rate,
            "cifl": {
                "auroc": cifl_r["final_metrics"].get("auroc", 0),
                "f1": cifl_r["final_metrics"].get("f1", 0),
                "comm_mb": cifl_r["final_comm_mb"],
            },
            "fedavg": {
                "auroc": fa_r["final_metrics"].get("auroc", 0),
                "f1": fa_r["final_metrics"].get("f1", 0),
                "comm_mb": fa_r["final_comm_mb"],
            },
        }

    # Summary
    print(f"\n{'='*60}")
    print(f"CLIENT DROPOUT SUMMARY ({TASK.upper()})")
    print(f"{'='*60}")
    print(f"  {'Dropout':<10} {'CI-FL AUROC':>12} {'FedAvg AUROC':>14} {'CI-FL Comm':>12} {'FedAvg Comm':>12}")
    for rate in DROPOUT_RATES:
        r = results[f"dropout_{rate}"]
        print(f"  {rate*100:<9.0f}% "
              f"{r['cifl']['auroc']:>12.4f} "
              f"{r['fedavg']['auroc']:>14.4f} "
              f"{r['cifl']['comm_mb']:>12.3f} "
              f"{r['fedavg']['comm_mb']:>12.3f}")

    save_results(results, "results/client_dropout_results.json")
    print(f"\nResults saved to results/client_dropout_results.json")


if __name__ == "__main__":
    main()
