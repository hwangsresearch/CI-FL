"""
FedPAQ baseline experiments:
- Quantization levels: s=4, 8, 16, 32
- Multi-seed (42, 123, 456) for s=8 (best comparable to CI-FL comm budget)
- Mortality + Sepsis tasks, 50 rounds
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
from src.fl.baselines.fedpaq import quantize_lora_state, fedpaq_size_bytes

NUM_ROUNDS = 50
EVAL_INTERVAL = 5
SEEDS = [42, 123, 456]
TASKS = ["mortality", "sepsis"]
QUANT_LEVELS = [4, 8, 16, 32]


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


def run_fedpaq(config, tensors, labels, cmeta, num_levels=8):
    """FedAvg with FedPAQ stochastic quantization."""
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
            # Quantize the LoRA state
            q_state = quantize_lora_state(update.lora_state, num_levels)
            q_update = LoRAUpdate(
                client_id=update.client_id, round_num=update.round_num,
                lora_state=q_state, delta_vector=update.delta_vector,
                num_samples=update.num_samples, metadata=update.metadata)
            updates.append(q_update)
            comm_bytes += fedpaq_size_bytes(update.lora_state, num_levels)

        global_state = aggregate_lora_states(updates)

        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
        history["round"].append(r + 1)
        history["auroc"].append(auroc)

    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": comm_bytes / (1024*1024),
            "history": history}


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
        print(f"FedPAQ EXPERIMENTS: {task.upper()}")
        print(f"{'='*60}")

        tensors, labels, cmeta = load_data(task)
        task_results = {}

        # EXP 1: Quantization level sweep (single seed=42)
        print(f"\n  [1] Quantization Level Sweep")
        task_results["level_sweep"] = {}
        for s in QUANT_LEVELS:
            set_seed(42)
            t0 = time.time()
            r = run_fedpaq(config, tensors, labels, cmeta, num_levels=s)
            elapsed = (time.time() - t0) / 60
            task_results["level_sweep"][str(s)] = {
                "final_metrics": r["final_metrics"],
                "final_comm_mb": r["final_comm_mb"],
                "elapsed_min": elapsed,
            }
            auroc = r["final_metrics"].get("auroc", 0)
            print(f"    s={s}: AUROC={auroc:.4f}, Comm={r['final_comm_mb']:.3f}MB, Time={elapsed:.1f}min")

        # EXP 2: Multi-seed for s=8 (comparable comm budget to CI-FL)
        print(f"\n  [2] Multi-seed (s=8)")
        seed_results = []
        for seed in SEEDS:
            set_seed(seed)
            t0 = time.time()
            r = run_fedpaq(config, tensors, labels, cmeta, num_levels=8)
            elapsed = (time.time() - t0) / 60
            auroc = r["final_metrics"].get("auroc", 0)
            f1 = r["final_metrics"].get("f1", 0)
            seed_results.append({
                "seed": seed, "auroc": auroc, "f1": f1,
                "comm_mb": r["final_comm_mb"], "elapsed_min": elapsed,
            })
            print(f"    seed={seed}: AUROC={auroc:.4f}, F1={f1:.4f}, Comm={r['final_comm_mb']:.3f}MB")

        aurocs = [s["auroc"] for s in seed_results]
        task_results["multi_seed_s8"] = {
            "seeds": seed_results,
            "auroc_mean": float(np.mean(aurocs)),
            "auroc_std": float(np.std(aurocs)),
            "comm_mean": float(np.mean([s["comm_mb"] for s in seed_results])),
        }
        print(f"    s=8 AUROC: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}")

        all_results[task] = task_results

    # Summary
    print(f"\n{'='*60}")
    print(f"FedPAQ SUMMARY")
    print(f"{'='*60}")
    for task in TASKS:
        print(f"\n  {task.upper()}:")
        print(f"  {'Levels':<8} {'AUROC':>8} {'Comm(MB)':>10}")
        for s in [str(x) for x in QUANT_LEVELS]:
            r = all_results[task]["level_sweep"][s]
            print(f"  s={s:<5} {r['final_metrics'].get('auroc',0):>8.4f} {r['final_comm_mb']:>10.3f}")
        ms = all_results[task]["multi_seed_s8"]
        print(f"  s=8 (3-seed): {ms['auroc_mean']:.4f} +/- {ms['auroc_std']:.4f}, Comm={ms['comm_mean']:.3f}MB")

    save_results(all_results, "results/fedpaq_results.json")
    print(f"\nAll results saved to results/fedpaq_results.json")


if __name__ == "__main__":
    main()
