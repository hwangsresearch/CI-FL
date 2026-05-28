"""
tau Sensitivity Analysis on eICU-CRD.

Tests tau in {0.01, 0.05, 0.1, 0.15, 0.2} on Mortality + Sepsis (eICU).
Single seed (42) for trend analysis.

Purpose: Show the tau sweet spot (0.15) generalizes to eICU dataset.
Addresses reviewer concern about dataset-dependent hyperparameter tuning.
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
SEED = 42
TASKS = ["mortality", "sepsis"]
TAUS = [0.01, 0.05, 0.1, 0.15, 0.2]

EICU_DATA_DIR = "data/eicu_processed"
EICU_EDGE_SERVERS = [
    {"name": "Edge-Medical", "clients": ["Med_Surg_ICU", "MICU", "CCU_CTICU"]},
    {"name": "Edge-Surgical", "clients": ["SICU", "CTICU", "Cardiac_ICU"]},
    {"name": "Edge-Neuro", "clients": ["Neuro_ICU"]},
]


def load_data(task):
    data = np.load(f"{EICU_DATA_DIR}/feature_tensors.npz")
    tensors = {int(k): v for k, v in data.items()}
    labels = pd.read_parquet(f"{EICU_DATA_DIR}/labels/{task}.parquet")
    with open(f"{EICU_DATA_DIR}/clients/client_metadata.pkl", "rb") as f:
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


def run_cifl_eicu(config, tensors, labels, cmeta, tau):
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
    for ei in EICU_EDGE_SERVERS:
        matching = [c for c in ei["clients"] if c in clients]
        if matching:
            edge_servers[ei["name"]] = EdgeServer(name=ei["name"], client_ids=matching, cache_config=cache_cfg)
    central = CentralServer()
    client_to_edge = {}
    for ename, es in edge_servers.items():
        for cid in es.client_ids:
            client_to_edge[cid] = ename

    total_hits, total_updates = 0, 0
    for r in range(NUM_ROUNDS):
        gs = central.get_global_state()
        if gs is not None:
            for c in clients.values():
                c.apply_update(gs)
        for cid, client in clients.items():
            update = client.train(r)
            if cid in client_to_edge:
                result = edge_servers[client_to_edge[cid]].receive_update(update)
                if result.hit:
                    total_hits += 1
                total_updates += 1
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
    hit_rate = total_hits / total_updates if total_updates > 0 else 0
    return {
        "final_metrics": gm,
        "final_comm_mb": comm["total_mb_received"],
        "avg_hit_rate": hit_rate,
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
        print(f"tau SENSITIVITY ON eICU: {task.upper()}")
        print(f"{'='*60}")

        tensors, labels, cmeta = load_data(task)
        task_results = {}

        for tau in TAUS:
            print(f"\n  tau = {tau}")
            set_seed(SEED)
            t0 = time.time()
            r = run_cifl_eicu(config, tensors, labels, cmeta, tau=tau)
            elapsed = (time.time() - t0) / 60
            task_results[str(tau)] = {
                "auroc": r["final_metrics"].get("auroc", 0),
                "f1": r["final_metrics"].get("f1", 0),
                "comm_mb": r["final_comm_mb"],
                "avg_hit_rate": r["avg_hit_rate"],
                "elapsed_min": elapsed,
            }
            print(f"    tau={tau}: AUROC={r['final_metrics'].get('auroc',0):.4f}, "
                  f"Comm={r['final_comm_mb']:.3f}MB, HitRate={r['avg_hit_rate']:.3f}, "
                  f"Time={elapsed:.1f}min")

        all_results[task] = task_results

    # Summary
    print(f"\n{'='*60}")
    print(f"eICU tau SENSITIVITY SUMMARY")
    print(f"{'='*60}")
    for task in TASKS:
        print(f"\n  {task.upper()}:")
        print(f"  {'tau':<8} {'AUROC':>8} {'Comm(MB)':>10} {'HitRate':>8}")
        for tau in TAUS:
            r = all_results[task][str(tau)]
            print(f"  {tau:<8} {r['auroc']:>8.4f} {r['comm_mb']:>10.3f} {r['avg_hit_rate']:>8.3f}")

    save_results(all_results, "results/tau_sensitivity_eicu_results.json")
    print(f"\nResults saved to results/tau_sensitivity_eicu_results.json")


if __name__ == "__main__":
    main()
