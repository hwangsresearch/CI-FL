"""
Additional experiments for ICDM submission:
1. FedProx baseline (mu=0.01)
2. Cache capacity K sensitivity (K=5,10,20,50)
3. Scalability test (3,6,9 clients)
All on Mortality + Sepsis tasks, 50 rounds.
"""

import sys, json, time, copy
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
from src.fl.baselines.fedprox import FedProxClient

NUM_ROUNDS = 50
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


# ============================================================
# EXPERIMENT 1: FedProx Baseline
# ============================================================
def run_fedprox(config, tensors, labels, cmeta, task, mu=0.01):
    mc, lc, fc = config["model"], config["lora"], config["fl"]
    clients, test_loaders = {}, {}

    for cname, info in cmeta["clients"].items():
        bm = make_model(config)
        lm = make_lora(bm, config)
        trl = create_client_dataloader(info["train_ids"], tensors, labels, batch_size=fc["local_batch_size"])
        vl = create_client_dataloader(info["val_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        test_loaders[cname] = create_client_dataloader(info["test_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        clients[cname] = FedProxClient(
            client_id=cname, model=lm, train_loader=trl, val_loader=vl,
            lr=fc["local_lr"], local_epochs=fc["local_epochs"], mu=mu, device="cuda")

    global_state = None
    comm_bytes = 0
    history = {"round": [], "auroc": [], "train_loss": []}

    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        updates, losses = [], []
        for cid, client in clients.items():
            update = client.train(r, global_state)
            updates.append(update)
            comm_bytes += update.size_bytes()
            losses.append(update.metadata.get("train_loss", 0))
        global_state = aggregate_lora_states(updates)

        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            print(f"    [{task}/FedProx] Round {r+1}: AUROC={auroc:.4f}, Loss={sum(losses)/len(losses):.4f}")
        history["round"].append(r + 1)
        history["auroc"].append(auroc)
        history["train_loss"].append(sum(losses)/len(losses))

    gm = evaluate_auroc(clients, test_loaders)
    return {**history, "final_metrics": gm, "comm_mb": comm_bytes / (1024*1024)}


# ============================================================
# EXPERIMENT 2: Cache Capacity K Sensitivity
# ============================================================
def run_cifl_with_k(config, tensors, labels, cmeta, task, K, tau=0.1):
    mc, lc, fc = config["model"], config["lora"], config["fl"]
    cc = config["cache"]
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

    cache_cfg = {
        "capacity": K,
        "similarity_threshold": tau,
        "ema_alpha": cc["ema_alpha"],
        "eviction_age_weight": cc["eviction_age_weight"],
        "eviction_novelty_weight": cc["eviction_novelty_weight"],
        "sync_interval": cc["sync_interval"],
        "novelty_threshold": cc["novelty_threshold"],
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

        hit_rate = round_hits / len(clients)
        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            comm = central.get_communication_stats()
            print(f"    [{task}/K={K}] Round {r+1}: AUROC={auroc:.4f}, HitRate={hit_rate:.2f}, Comm={comm['total_mb_received']:.3f}MB")

        history["round"].append(r + 1)
        history["auroc"].append(auroc)
        history["train_loss"].append(sum(losses)/len(losses))
        history["cache_hit_rate"].append(hit_rate)
        history["comm_mb"].append(central.get_communication_stats()["total_mb_received"])

    gm = evaluate_auroc(clients, test_loaders)
    comm = central.get_communication_stats()
    return {**history, "final_metrics": gm, "final_comm_mb": comm["total_mb_received"], "K": K}


# ============================================================
# EXPERIMENT 3: Scalability (varying number of clients)
# ============================================================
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
    9: None,  # Use all clients (default config)
}


def run_scalability(config, tensors, labels, cmeta, task, n_clients, tau=0.1):
    mc, lc, fc = config["model"], config["lora"], config["fl"]
    cc = config["cache"]

    if SCALABILITY_CONFIGS[n_clients] is None:
        client_subset = list(cmeta["clients"].keys())
        edge_map = {ei["name"]: ei["clients"] for ei in config["edge_servers"]}
    else:
        edge_map = SCALABILITY_CONFIGS[n_clients]
        client_subset = [c for clients in edge_map.values() for c in clients]

    clients, test_loaders = {}, {}
    for cname in client_subset:
        if cname not in cmeta["clients"]:
            continue
        info = cmeta["clients"][cname]
        bm = make_model(config)
        lm = make_lora(bm, config)
        trl = create_client_dataloader(info["train_ids"], tensors, labels, batch_size=fc["local_batch_size"])
        vl = create_client_dataloader(info["val_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        test_loaders[cname] = create_client_dataloader(info["test_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        clients[cname] = FLClient(
            client_id=cname, model=lm, train_loader=trl, val_loader=vl,
            lr=fc["local_lr"], local_epochs=fc["local_epochs"], device="cuda")

    cache_cfg = {
        "capacity": cc["capacity"],
        "similarity_threshold": tau,
        "ema_alpha": cc["ema_alpha"],
        "eviction_age_weight": cc["eviction_age_weight"],
        "eviction_novelty_weight": cc["eviction_novelty_weight"],
        "sync_interval": cc["sync_interval"],
        "novelty_threshold": cc["novelty_threshold"],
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

    # Also run FedAvg for this client config
    fa_global, fa_comm = None, 0

    history_cifl = {"round": [], "auroc": [], "comm_mb": [], "cache_hit_rate": []}
    history_fa = {"round": [], "auroc": [], "comm_mb": []}

    # Separate clients for FedAvg
    fa_clients, fa_test = {}, {}
    for cname in client_subset:
        if cname not in cmeta["clients"]:
            continue
        info = cmeta["clients"][cname]
        bm = make_model(config)
        lm = make_lora(bm, config)
        trl = create_client_dataloader(info["train_ids"], tensors, labels, batch_size=fc["local_batch_size"])
        vl = create_client_dataloader(info["val_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        fa_test[cname] = create_client_dataloader(info["test_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        fa_clients[cname] = FLClient(
            client_id=cname, model=lm, train_loader=trl, val_loader=vl,
            lr=fc["local_lr"], local_epochs=fc["local_epochs"], device="cuda")

    for r in range(NUM_ROUNDS):
        # === CI-FL ===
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

        # === FedAvg ===
        if fa_global is not None:
            for c in fa_clients.values():
                c.apply_update(fa_global)
        fa_updates = []
        for cid, client in fa_clients.items():
            update = client.train(r)
            fa_updates.append(update)
            fa_comm += update.size_bytes()
        fa_global = aggregate_lora_states(fa_updates)

        hit_rate = hits / len(clients)
        auroc_cifl, auroc_fa = 0, 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm_c = evaluate_auroc(clients, test_loaders)
            gm_f = evaluate_auroc(fa_clients, fa_test)
            auroc_cifl = gm_c.get("auroc", 0)
            auroc_fa = gm_f.get("auroc", 0)
            comm = central.get_communication_stats()
            print(f"    [{task}/N={n_clients}] Round {r+1}: "
                  f"CI-FL={auroc_cifl:.4f} FedAvg={auroc_fa:.4f} HitRate={hit_rate:.2f}")

        history_cifl["round"].append(r + 1)
        history_cifl["auroc"].append(auroc_cifl)
        history_cifl["comm_mb"].append(central.get_communication_stats()["total_mb_received"])
        history_cifl["cache_hit_rate"].append(hit_rate)

        history_fa["round"].append(r + 1)
        history_fa["auroc"].append(auroc_fa)
        history_fa["comm_mb"].append(fa_comm / (1024*1024))

    gm_c = evaluate_auroc(clients, test_loaders)
    gm_f = evaluate_auroc(fa_clients, fa_test)
    comm = central.get_communication_stats()

    return {
        "n_clients": n_clients,
        "cifl": {**history_cifl, "final_metrics": gm_c, "final_comm_mb": comm["total_mb_received"]},
        "fedavg": {**history_fa, "final_metrics": gm_f, "final_comm_mb": fa_comm / (1024*1024)},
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
        print(f"TASK: {task.upper()}")
        print(f"{'='*60}")

        tensors, labels, cmeta = load_data(task)
        task_results = {}

        # === EXP 1: FedProx ===
        print(f"\n  [EXP 1] FedProx (mu=0.01)")
        set_seed(42)
        t0 = time.time()
        fp = run_fedprox(config, tensors, labels, cmeta, task, mu=0.01)
        fp["elapsed_min"] = (time.time() - t0) / 60
        task_results["fedprox"] = fp
        print(f"  FedProx FINAL: AUROC={fp['final_metrics'].get('auroc',0):.4f}, "
              f"Comm={fp['comm_mb']:.3f}MB, Time={fp['elapsed_min']:.1f}min")

        # === EXP 2: K sensitivity (with τ=0.1) ===
        task_results["k_experiments"] = {}
        for K in [5, 10, 20, 50]:
            print(f"\n  [EXP 2] Cache Capacity K={K} (τ=0.1)")
            set_seed(42)
            t0 = time.time()
            kr = run_cifl_with_k(config, tensors, labels, cmeta, task, K=K, tau=0.1)
            kr["elapsed_min"] = (time.time() - t0) / 60
            task_results["k_experiments"][str(K)] = kr
            fm = kr["final_metrics"]
            print(f"  K={K} FINAL: AUROC={fm.get('auroc',0):.4f}, "
                  f"Comm={kr['final_comm_mb']:.3f}MB, Time={kr['elapsed_min']:.1f}min")

        # === EXP 3: Scalability ===
        task_results["scalability"] = {}
        for n in [3, 6, 9]:
            print(f"\n  [EXP 3] Scalability N={n} clients (τ=0.1)")
            set_seed(42)
            t0 = time.time()
            sr = run_scalability(config, tensors, labels, cmeta, task, n_clients=n, tau=0.1)
            sr["elapsed_min"] = (time.time() - t0) / 60
            task_results["scalability"][str(n)] = sr
            print(f"  N={n} FINAL: CI-FL={sr['cifl']['final_metrics'].get('auroc',0):.4f}, "
                  f"FedAvg={sr['fedavg']['final_metrics'].get('auroc',0):.4f}, "
                  f"Time={sr['elapsed_min']:.1f}min")

        all_results[task] = task_results

        # Print summary
        print(f"\n{'='*60}")
        print(f"SUMMARY - {task.upper()}")
        print(f"{'='*60}")

        print(f"\n  FedProx: AUROC={task_results['fedprox']['final_metrics'].get('auroc',0):.4f}")

        print(f"\n  K Sensitivity (τ=0.1):")
        print(f"  {'K':<6} {'AUROC':>8} {'Comm(MB)':>10}")
        for K in ["5", "10", "20", "50"]:
            kr = task_results["k_experiments"][K]
            print(f"  {K:<6} {kr['final_metrics'].get('auroc',0):>8.4f} {kr['final_comm_mb']:>10.3f}")

        print(f"\n  Scalability:")
        print(f"  {'N':<6} {'CI-FL':>8} {'FedAvg':>8} {'CI-FL Comm':>12} {'FedAvg Comm':>12}")
        for n in ["3", "6", "9"]:
            sr = task_results["scalability"][n]
            print(f"  {n:<6} {sr['cifl']['final_metrics'].get('auroc',0):>8.4f} "
                  f"{sr['fedavg']['final_metrics'].get('auroc',0):>8.4f} "
                  f"{sr['cifl']['final_comm_mb']:>12.3f} "
                  f"{sr['fedavg']['final_comm_mb']:>12.3f}")

    save_results(all_results, "results/additional_experiment_results.json")
    print(f"\n\nAll results saved to results/additional_experiment_results.json")


if __name__ == "__main__":
    main()
