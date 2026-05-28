"""
FedProx Sepsis supplement + multi-seed for both tasks.
Previously only Mortality single seed was done.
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
from src.fl.communication import aggregate_lora_states
from src.fl.baselines.fedprox import FedProxClient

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


def run_fedprox(config, tensors, labels, cmeta, mu=0.01):
    fc = config["fl"]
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

    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)
        updates = []
        for cid, client in clients.items():
            update = client.train(r, global_state)
            updates.append(update)
            comm_bytes += update.size_bytes()
        global_state = aggregate_lora_states(updates)

        if (r + 1) % EVAL_INTERVAL == 0:
            gm = evaluate_auroc(clients, test_loaders)
            print(f"      Round {r+1}: AUROC={gm.get('auroc',0):.4f}")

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

    for task in TASKS:
        print(f"\n{'='*60}")
        print(f"FedProx MULTI-SEED: {task.upper()}")
        print(f"{'='*60}")

        tensors, labels, cmeta = load_data(task)
        seed_results = []

        for seed in SEEDS:
            set_seed(seed)
            t0 = time.time()
            print(f"\n  seed={seed}")
            r = run_fedprox(config, tensors, labels, cmeta, mu=0.01)
            elapsed = (time.time() - t0) / 60
            auroc = r["final_metrics"].get("auroc", 0)
            f1 = r["final_metrics"].get("f1", 0)
            seed_results.append({
                "seed": seed, "auroc": auroc, "f1": f1,
                "comm_mb": r["final_comm_mb"], "elapsed_min": elapsed,
            })
            print(f"  [{task}/FedProx] seed={seed}: AUROC={auroc:.4f}, F1={f1:.4f}, Time={elapsed:.1f}min")

        aurocs = [s["auroc"] for s in seed_results]
        all_results[task] = {
            "seeds": seed_results,
            "auroc_mean": float(np.mean(aurocs)),
            "auroc_std": float(np.std(aurocs)),
            "f1_mean": float(np.mean([s["f1"] for s in seed_results])),
            "comm_mean": float(np.mean([s["comm_mb"] for s in seed_results])),
        }
        print(f"  FedProx {task}: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}")

    save_results(all_results, "results/fedprox_multiseed_results.json")
    print(f"\nResults saved to results/fedprox_multiseed_results.json")


if __name__ == "__main__":
    main()
