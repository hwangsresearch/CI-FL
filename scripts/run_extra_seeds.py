"""
Extra Seeds Extension: Run seeds {789, 1000} for 6 methods.
Combined with the existing {42, 123, 456} results, this gives 5-seed multi-run.

Purpose:
- Increase statistical power (n=3 -> n=5)
- Reviewer may reject 3-seed as insufficient
- Enables stronger Wilcoxon test (requires n>=5 for p-values)
"""

import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import numpy as np
import pandas as pd
import torch
from scipy import stats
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
from src.fl.baselines.topk import topk_compress, topk_size_bytes
from src.fl.baselines.fedpaq import quantize_lora_state, fedpaq_size_bytes

NUM_ROUNDS = 50
EVAL_INTERVAL = 5
EXTRA_SEEDS = [789, 1000]  # added to existing {42, 123, 456}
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
            "f1": f1_score(yt, ypr, zero_division=0),
        }
    return {}


def run_cifl(config, tensors, labels, cmeta, tau=0.15):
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
    return {"final_metrics": gm, "final_comm_mb": comm["total_mb_received"]}


def run_fedavg(config, tensors, labels, cmeta):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    global_state = None
    comm_bytes = 0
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
    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": comm_bytes / (1024*1024)}


def run_local_only(config, tensors, labels, cmeta):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    for r in range(NUM_ROUNDS):
        for client in clients.values():
            client.train(r)
    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": 0}


def run_topk(config, tensors, labels, cmeta, ratio=0.3):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    global_state = None
    comm_bytes = 0
    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        updates = []
        for cid, client in clients.items():
            update = client.train(r)
            compressed_state = topk_compress(update.lora_state, ratio)
            compressed_update = LoRAUpdate(
                client_id=update.client_id, round_num=update.round_num,
                lora_state=compressed_state, delta_vector=update.delta_vector,
                num_samples=update.num_samples, metadata=update.metadata)
            updates.append(compressed_update)
            comm_bytes += topk_size_bytes(update.lora_state, ratio)
        global_state = aggregate_lora_states(updates)
    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": comm_bytes / (1024*1024)}


def run_fedpaq(config, tensors, labels, cmeta, num_levels=8):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    global_state = None
    comm_bytes = 0
    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        updates = []
        for cid, client in clients.items():
            update = client.train(r)
            q_state = quantize_lora_state(update.lora_state, num_levels)
            q_update = LoRAUpdate(
                client_id=update.client_id, round_num=update.round_num,
                lora_state=q_state, delta_vector=update.delta_vector,
                num_samples=update.num_samples, metadata=update.metadata)
            updates.append(q_update)
            comm_bytes += fedpaq_size_bytes(update.lora_state, num_levels)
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
    all_results = {}

    methods = {
        "cifl_0.15": lambda cfg, t, l, c: run_cifl(cfg, t, l, c, tau=0.15),
        "fedavg": run_fedavg,
        "local_only": run_local_only,
        "topk_0.3": lambda cfg, t, l, c: run_topk(cfg, t, l, c, ratio=0.3),
        "fedpaq_s8": lambda cfg, t, l, c: run_fedpaq(cfg, t, l, c, num_levels=8),
    }

    for task in TASKS:
        print(f"\n{'='*60}")
        print(f"EXTRA SEEDS: {task.upper()}")
        print(f"{'='*60}")

        tensors, labels, cmeta = load_data(task)
        task_results = {}

        for method_name, runner in methods.items():
            print(f"\n  {method_name}")
            seed_results = []
            for seed in EXTRA_SEEDS:
                set_seed(seed)
                t0 = time.time()
                r = runner(config, tensors, labels, cmeta)
                elapsed = (time.time() - t0) / 60
                auroc = r["final_metrics"].get("auroc", 0)
                f1 = r["final_metrics"].get("f1", 0)
                comm = r.get("final_comm_mb", 0)
                seed_results.append({
                    "seed": seed, "auroc": auroc, "f1": f1,
                    "comm_mb": comm, "elapsed_min": elapsed,
                })
                print(f"    [{task}/{method_name}] seed={seed}: "
                      f"AUROC={auroc:.4f}, F1={f1:.4f}, Comm={comm:.3f}MB, "
                      f"Time={elapsed:.1f}min")
            task_results[method_name] = seed_results

        all_results[task] = task_results

    save_results(all_results, "results/extra_seeds_results.json")
    print(f"\nResults saved to results/extra_seeds_results.json")
    print("\nNOTE: Combine with existing reinforcement_results.json for 5-seed analysis.")


if __name__ == "__main__":
    main()
