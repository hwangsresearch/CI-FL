"""
Advanced communication-efficient FL baselines:
1. PowerSGD (low-rank gradient compression, rank=1,2,4)
2. DGC (Deep Gradient Compression with error feedback, sparsity=0.9,0.99)
3. LAG (Lazily Aggregated Gradient, xi=0.01,0.1,0.5)

All methods are tested with 3-seed multi-run on Mortality + Sepsis (MIMIC-IV).

These are the 3 baselines that are CLOSEST to CI-FL in spirit:
- PowerSGD: compression-based
- DGC: sparsification with error feedback
- LAG: **most similar** — trigger-based selective forwarding per client

Required comparison to justify CI-FL's novelty against selective forwarding methods.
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
from src.fl.communication import LoRAUpdate, aggregate_lora_states
from src.fl.baselines.powersgd import powersgd_compress_state, powersgd_size_bytes
from src.fl.baselines.dgc import DGCCompressor
from src.fl.baselines.lag import LAGCompressor, lag_size_bytes

NUM_ROUNDS = 50
EVAL_INTERVAL = 5
SEEDS = [42, 123, 456]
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


# ============================================================
# PowerSGD
# ============================================================

def run_powersgd(config, tensors, labels, cmeta, rank=2):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    global_state = None
    comm_bytes = 0
    q_memories = {cid: None for cid in clients}  # warm-start memory per client

    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        updates = []
        for cid, client in clients.items():
            update = client.train(r)
            compressed_state, new_q = powersgd_compress_state(
                update.lora_state, rank=rank, q_memory=q_memories[cid])
            q_memories[cid] = new_q
            comp_update = LoRAUpdate(
                client_id=update.client_id, round_num=update.round_num,
                lora_state=compressed_state, delta_vector=update.delta_vector,
                num_samples=update.num_samples, metadata=update.metadata)
            updates.append(comp_update)
            comm_bytes += powersgd_size_bytes(update.lora_state, rank=rank)
        global_state = aggregate_lora_states(updates)

    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": comm_bytes / (1024*1024)}


# ============================================================
# DGC
# ============================================================

def run_dgc(config, tensors, labels, cmeta, sparsity=0.99):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    global_state = None
    comm_bytes = 0
    # Each client has its own DGC compressor (maintains residual buffer)
    dgc_compressors = {cid: DGCCompressor(sparsity=sparsity, momentum=0.9) for cid in clients}

    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        updates = []
        for cid, client in clients.items():
            update = client.train(r)
            compressed_state = dgc_compressors[cid].compress(update.lora_state)
            comp_update = LoRAUpdate(
                client_id=update.client_id, round_num=update.round_num,
                lora_state=compressed_state, delta_vector=update.delta_vector,
                num_samples=update.num_samples, metadata=update.metadata)
            updates.append(comp_update)
            comm_bytes += dgc_compressors[cid].size_bytes(update.lora_state)
        global_state = aggregate_lora_states(updates)

    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": comm_bytes / (1024*1024)}


# ============================================================
# LAG
# ============================================================

def run_lag(config, tensors, labels, cmeta, xi=0.1):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    global_state = None
    comm_bytes = 0
    lag_compressor = LAGCompressor(xi=xi)
    total_sent = 0
    total_attempted = 0

    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        updates = []
        for cid, client in clients.items():
            update = client.train(r)
            total_attempted += 1
            if lag_compressor.should_send(cid, update.lora_state):
                lag_compressor.update_last_sent(cid, update.lora_state)
                updates.append(update)
                comm_bytes += lag_size_bytes(update.lora_state)
                total_sent += 1
            else:
                # Use stale update from last transmission
                stale = lag_compressor.get_stale_state(cid)
                if stale is not None:
                    stale_update = LoRAUpdate(
                        client_id=update.client_id, round_num=update.round_num,
                        lora_state=stale, delta_vector=update.delta_vector,
                        num_samples=update.num_samples, metadata=update.metadata)
                    updates.append(stale_update)
        if updates:
            global_state = aggregate_lora_states(updates)

    gm = evaluate_auroc(clients, test_loaders)
    send_rate = total_sent / total_attempted if total_attempted > 0 else 0
    return {
        "final_metrics": gm,
        "final_comm_mb": comm_bytes / (1024*1024),
        "send_rate": send_rate,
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

    # Method configurations
    methods = {
        "powersgd_r1": lambda cfg, t, l, c: run_powersgd(cfg, t, l, c, rank=1),
        "powersgd_r2": lambda cfg, t, l, c: run_powersgd(cfg, t, l, c, rank=2),
        "powersgd_r4": lambda cfg, t, l, c: run_powersgd(cfg, t, l, c, rank=4),
        "dgc_s0.9": lambda cfg, t, l, c: run_dgc(cfg, t, l, c, sparsity=0.9),
        "dgc_s0.99": lambda cfg, t, l, c: run_dgc(cfg, t, l, c, sparsity=0.99),
        "lag_xi0.01": lambda cfg, t, l, c: run_lag(cfg, t, l, c, xi=0.01),
        "lag_xi0.1": lambda cfg, t, l, c: run_lag(cfg, t, l, c, xi=0.1),
        "lag_xi0.5": lambda cfg, t, l, c: run_lag(cfg, t, l, c, xi=0.5),
    }

    for task in TASKS:
        print(f"\n{'='*60}")
        print(f"ADVANCED BASELINES: {task.upper()}")
        print(f"{'='*60}")

        tensors, labels, cmeta = load_data(task)
        task_results = {}

        for method_name, runner in methods.items():
            print(f"\n  {method_name}")
            seed_results = []
            for seed in SEEDS:
                set_seed(seed)
                t0 = time.time()
                r = runner(config, tensors, labels, cmeta)
                elapsed = (time.time() - t0) / 60
                auroc = r["final_metrics"].get("auroc", 0)
                f1 = r["final_metrics"].get("f1", 0)
                comm = r.get("final_comm_mb", 0)
                extra = {"send_rate": r["send_rate"]} if "send_rate" in r else {}
                seed_results.append({
                    "seed": seed, "auroc": auroc, "f1": f1,
                    "comm_mb": comm, "elapsed_min": elapsed, **extra,
                })
                extra_str = f", send_rate={extra['send_rate']:.2f}" if extra else ""
                print(f"    [{task}/{method_name}] seed={seed}: "
                      f"AUROC={auroc:.4f}, F1={f1:.4f}, Comm={comm:.3f}MB{extra_str}, "
                      f"Time={elapsed:.1f}min")

            aurocs = [s["auroc"] for s in seed_results]
            task_results[method_name] = {
                "seeds": seed_results,
                "auroc_mean": float(np.mean(aurocs)),
                "auroc_std": float(np.std(aurocs)),
                "f1_mean": float(np.mean([s["f1"] for s in seed_results])),
                "comm_mean": float(np.mean([s["comm_mb"] for s in seed_results])),
            }
            print(f"    [{task}/{method_name}] AUROC: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}")

        all_results[task] = task_results

    # Summary
    print(f"\n{'='*60}")
    print(f"ADVANCED BASELINES SUMMARY")
    print(f"{'='*60}")
    print(f"\nReference points (from earlier experiments):")
    print(f"  FedAvg Mortality: 0.8149 +/- 0.0047 @ 14.06MB")
    print(f"  CI-FL Mortality: 0.8054 +/- 0.0095 @ 4.39MB (69% savings)")
    print(f"  FedPAQ s=8 Mortality: 0.8145 +/- 0.0068 @ 1.37MB (90% savings)")

    for task in TASKS:
        print(f"\n  {task.upper()}:")
        print(f"  {'Method':<15} {'AUROC (mean ± std)':>24} {'Comm(MB)':>12}")
        print(f"  {'-'*52}")
        for mname in methods.keys():
            r = all_results[task][mname]
            print(f"  {mname:<15} {r['auroc_mean']:.4f} +/- {r['auroc_std']:.4f}  {r['comm_mean']:>12.3f}")

    save_results(all_results, "results/advanced_baselines_results.json")
    print(f"\nResults saved to results/advanced_baselines_results.json")


if __name__ == "__main__":
    main()
