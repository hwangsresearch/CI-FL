"""
Supplement experiments: K sensitivity + Scalability for Sepsis.
Previously only completed for Mortality due to unicode errors (now fixed).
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
TASK = "sepsis"

SCALABILITY_CONFIGS = {
    3: {
        "Edge-Medical": ["Medical_Intensive_Care_Unit_MICU"],
        "Edge-Surgical": ["Cardiac_Vascular_Intensive_Care_Unit_CVICU"],
        "Edge-Neuro": ["Neuro_Intermediate"],
    },
    6: {
        "Edge-Medical": ["Medical_Intensive_Care_Unit_MICU", "Coronary_Care_Unit_CCU"],
        "Edge-Surgical": ["Cardiac_Vascular_Intensive_Care_Unit_CVICU", "Trauma_SICU_TSICU"],
        "Edge-Neuro": ["Neuro_Intermediate", "Neuro_Surgical_Intensive_Care_Unit_Neuro_SICU"],
    },
    9: None,
}


def load_data():
    data = np.load("data/processed/feature_tensors.npz")
    tensors = {int(k): v for k, v in data.items()}
    labels = pd.read_parquet(f"data/processed/labels/{TASK}.parquet")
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


def evaluate_auroc(clients, test_loaders):
    all_probs, all_labels = [], []
    for cid, client in clients.items():
        model = client.model if hasattr(client, 'model') else None
        if model is None:
            continue
        model.eval()
        model.to("cuda")
        with torch.no_grad():
            for x, y in test_loaders[cid]:
                x = x.to("cuda")
                logits = model(x).squeeze(-1)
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


def make_clients(config, tensors, labels, cmeta, client_subset=None):
    fc = config["fl"]
    clients, test_loaders = {}, {}
    items = cmeta["clients"].items()
    if client_subset:
        items = [(k, v) for k, v in items if k in client_subset]
    for cname, info in items:
        bm = make_model(config)
        lm = make_lora(bm, config)
        trl = create_client_dataloader(info["train_ids"], tensors, labels, batch_size=fc["local_batch_size"])
        vl = create_client_dataloader(info["val_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        test_loaders[cname] = create_client_dataloader(info["test_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        clients[cname] = FLClient(
            client_id=cname, model=lm, train_loader=trl, val_loader=vl,
            lr=fc["local_lr"], local_epochs=fc["local_epochs"], device="cuda")
    return clients, test_loaders


# ============================================================
# K Sensitivity (Sepsis, tau=0.1)
# ============================================================

def run_k_sensitivity(config, tensors, labels, cmeta, K, tau=0.1):
    clients, test_loaders = make_clients(config, tensors, labels, cmeta)
    cc = config["cache"]
    cache_cfg = {
        "capacity": K, "similarity_threshold": tau,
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

        if (r + 1) % EVAL_INTERVAL == 0:
            gm = evaluate_auroc(clients, test_loaders)
            comm = central.get_communication_stats()
            print(f"    [Sepsis/K={K}] Round {r+1}: AUROC={gm.get('auroc',0):.4f}, Comm={comm['total_mb_received']:.3f}MB")

    gm = evaluate_auroc(clients, test_loaders)
    comm = central.get_communication_stats()
    return {"final_metrics": gm, "final_comm_mb": comm["total_mb_received"], "K": K}


# ============================================================
# Scalability (Sepsis, tau=0.1)
# ============================================================

def run_scalability(config, tensors, labels, cmeta, n_clients, tau=0.1):
    cc = config["cache"]

    if SCALABILITY_CONFIGS[n_clients] is None:
        client_subset = list(cmeta["clients"].keys())
        edge_map = {ei["name"]: ei["clients"] for ei in config["edge_servers"]}
    else:
        edge_map = SCALABILITY_CONFIGS[n_clients]
        client_subset = [c for cl in edge_map.values() for c in cl]

    # CI-FL
    clients, test_loaders = make_clients(config, tensors, labels, cmeta, client_subset)
    cache_cfg = {
        "capacity": cc["capacity"], "similarity_threshold": tau,
        "ema_alpha": cc["ema_alpha"], "eviction_age_weight": cc["eviction_age_weight"],
        "eviction_novelty_weight": cc["eviction_novelty_weight"],
        "sync_interval": cc["sync_interval"], "novelty_threshold": cc["novelty_threshold"],
        "distance_metric": cc["distance_metric"],
    }
    edge_servers = {}
    for ename, ecl in edge_map.items():
        matching = [c for c in ecl if c in clients]
        if matching:
            edge_servers[ename] = EdgeServer(name=ename, client_ids=matching, cache_config=cache_cfg)
    central = CentralServer()
    client_to_edge = {}
    for ename, es in edge_servers.items():
        for cid in es.client_ids:
            client_to_edge[cid] = ename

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

        if (r + 1) % EVAL_INTERVAL == 0:
            gm = evaluate_auroc(clients, test_loaders)
            print(f"    [Sepsis/N={n_clients}/CI-FL] Round {r+1}: AUROC={gm.get('auroc',0):.4f}")

    gm_cifl = evaluate_auroc(clients, test_loaders)
    comm_cifl = central.get_communication_stats()["total_mb_received"]

    # FedAvg
    fa_clients, fa_test = make_clients(config, tensors, labels, cmeta, client_subset)
    fa_global = None
    fa_comm = 0

    for r in range(NUM_ROUNDS):
        if fa_global is not None:
            for c in fa_clients.values():
                c.apply_update(fa_global)
        updates = []
        for cid, client in fa_clients.items():
            update = client.train(r)
            updates.append(update)
            fa_comm += update.size_bytes()
        fa_global = aggregate_lora_states(updates)

        if (r + 1) % EVAL_INTERVAL == 0:
            gm = evaluate_auroc(fa_clients, fa_test)
            print(f"    [Sepsis/N={n_clients}/FedAvg] Round {r+1}: AUROC={gm.get('auroc',0):.4f}")

    gm_fa = evaluate_auroc(fa_clients, fa_test)

    return {
        "n_clients": n_clients,
        "cifl": {"final_metrics": gm_cifl, "final_comm_mb": comm_cifl},
        "fedavg": {"final_metrics": gm_fa, "final_comm_mb": fa_comm / (1024*1024)},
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
    tensors, labels, cmeta = load_data()
    results = {}

    # === K Sensitivity (Sepsis) ===
    print(f"\n{'='*60}")
    print(f"K SENSITIVITY - SEPSIS (tau=0.1)")
    print(f"{'='*60}")
    results["k_sensitivity"] = {}
    for K in [5, 10, 20, 50]:
        print(f"\n  K={K}")
        set_seed(42)
        t0 = time.time()
        r = run_k_sensitivity(config, tensors, labels, cmeta, K=K, tau=0.1)
        elapsed = (time.time() - t0) / 60
        results["k_sensitivity"][str(K)] = r
        print(f"  K={K} FINAL: AUROC={r['final_metrics'].get('auroc',0):.4f}, Comm={r['final_comm_mb']:.3f}MB, Time={elapsed:.1f}min")

    # === Scalability (Sepsis) ===
    print(f"\n{'='*60}")
    print(f"SCALABILITY - SEPSIS (tau=0.1)")
    print(f"{'='*60}")
    results["scalability"] = {}
    for n in [3, 6, 9]:
        print(f"\n  N={n}")
        set_seed(42)
        t0 = time.time()
        r = run_scalability(config, tensors, labels, cmeta, n_clients=n, tau=0.1)
        elapsed = (time.time() - t0) / 60
        results["scalability"][str(n)] = r
        print(f"  N={n} FINAL: CI-FL={r['cifl']['final_metrics'].get('auroc',0):.4f}, "
              f"FedAvg={r['fedavg']['final_metrics'].get('auroc',0):.4f}, Time={elapsed:.1f}min")

    # Summary
    print(f"\n{'='*60}")
    print(f"SEPSIS SUPPLEMENT SUMMARY")
    print(f"{'='*60}")

    print(f"\n  K Sensitivity:")
    print(f"  {'K':<6} {'AUROC':>8} {'Comm(MB)':>10}")
    for K in ["5", "10", "20", "50"]:
        r = results["k_sensitivity"][K]
        print(f"  {K:<6} {r['final_metrics'].get('auroc',0):>8.4f} {r['final_comm_mb']:>10.3f}")

    print(f"\n  Scalability:")
    print(f"  {'N':<6} {'CI-FL':>8} {'FedAvg':>8}")
    for n in ["3", "6", "9"]:
        r = results["scalability"][n]
        print(f"  {n:<6} {r['cifl']['final_metrics'].get('auroc',0):>8.4f} {r['fedavg']['final_metrics'].get('auroc',0):>8.4f}")

    save_results(results, "results/sepsis_supplement_results.json")
    print(f"\n\nAll results saved to results/sepsis_supplement_results.json")


if __name__ == "__main__":
    main()
