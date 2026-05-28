"""
Full experiment script for conference submission.
Runs CI-FL, FedAvg, Local Only on Mortality + Sepsis tasks.
Evaluates AUROC, collects cache stats, saves all results.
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
from src.fl.orchestrator import FLOrchestrator
from src.fl.baselines.fedavg import FedAvgOrchestrator
from src.fl.baselines.local_only import LocalOnlyOrchestrator

NUM_ROUNDS = 50
EVAL_INTERVAL = 5  # evaluate AUROC every N rounds
TASKS = ["mortality", "sepsis"]
METHODS = ["cifl", "fedavg", "local_only"]


def load_data(task: str):
    data = np.load("data/processed/feature_tensors.npz")
    tensors = {int(k): v for k, v in data.items()}
    labels = pd.read_parquet(f"data/processed/labels/{task}.parquet")
    with open("data/processed/clients/client_metadata.pkl", "rb") as f:
        cmeta = pickle.load(f)
    return tensors, labels, cmeta


def make_model(config):
    mc = config["model"]
    return ClinicalTransformer(
        d_input=mc["d_input"], d_model=mc["d_model"],
        n_layers=mc["n_layers"], n_heads=mc["n_heads"],
        d_ff=mc["d_ff"], dropout=mc["dropout"], max_seq_len=mc["max_seq_len"],
    )


def make_lora(base, config):
    lc = config["lora"]
    return LoRAModel(base, LoRAConfig(
        r=lc["r"], alpha=lc["alpha"],
        dropout=lc["dropout"], target_modules=lc["target_modules"],
    ))


def make_clients(config, tensors, labels, cmeta):
    mc, lc, fc = config["model"], config["lora"], config["fl"]
    clients, test_loaders, val_loaders = {}, {}, {}

    for cname, info in cmeta["clients"].items():
        bm = make_model(config)
        lm = make_lora(bm, config)
        trl = create_client_dataloader(info["train_ids"], tensors, labels, batch_size=fc["local_batch_size"])
        vl = create_client_dataloader(info["val_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        tel = create_client_dataloader(info["test_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)

        clients[cname] = FLClient(
            client_id=cname, model=lm, train_loader=trl, val_loader=vl,
            lr=fc["local_lr"], local_epochs=fc["local_epochs"], device="cuda",
        )
        test_loaders[cname] = tel
        val_loaders[cname] = vl

    return clients, test_loaders, val_loaders


def evaluate_auroc(clients, test_loaders, device="cuda"):
    """Evaluate AUROC on all clients' test data."""
    all_probs, all_labels = [], []
    per_client = {}

    for cid, client in clients.items():
        client.model.eval()
        client.model.to(device)
        probs, labels = [], []

        with torch.no_grad():
            for x, y in test_loaders[cid]:
                x = x.to(device)
                logits = client.model(x).squeeze(-1)
                p = torch.sigmoid(logits)
                probs.extend(p.cpu().numpy())
                labels.extend(y.numpy())

        y_true = np.array(labels)
        y_prob = np.array(probs)
        all_probs.extend(probs)
        all_labels.extend(labels)

        if len(np.unique(y_true)) > 1:
            per_client[cid] = {
                "auroc": roc_auc_score(y_true, y_prob),
                "f1": f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0),
                "accuracy": accuracy_score(y_true, (y_prob >= 0.5).astype(int)),
            }

    # Global
    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    global_metrics = {}
    if len(np.unique(y_true)) > 1:
        global_metrics = {
            "auroc": roc_auc_score(y_true, y_prob),
            "auprc": average_precision_score(y_true, y_prob),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
        }

    return global_metrics, per_client


def run_cifl(config, tensors, labels, cmeta, task, num_rounds):
    clients, test_loaders, _ = make_clients(config, tensors, labels, cmeta)
    cc = config["cache"]
    cache_cfg = {k: cc[k] for k in [
        "capacity", "similarity_threshold", "ema_alpha",
        "eviction_age_weight", "eviction_novelty_weight",
        "sync_interval", "novelty_threshold", "distance_metric",
    ]}

    edge_servers = {}
    for ei in config["edge_servers"]:
        matching = [c for c in ei.get("clients", []) if c in clients]
        if matching:
            edge_servers[ei["name"]] = EdgeServer(name=ei["name"], client_ids=matching, cache_config=cache_cfg)

    central = CentralServer()
    bm = make_model(config)
    lcfg = LoRAConfig(**{k: v for k, v in config["lora"].items()})

    # Track metrics over rounds
    history = {"round": [], "train_loss": [], "auroc": [], "f1": [], "accuracy": [],
               "comm_mb": [], "cache_hit_rate": [], "cache_stats": []}

    # Manual training loop for eval at intervals
    orch = FLOrchestrator(
        base_model=bm, lora_config=lcfg, clients=clients,
        edge_servers=edge_servers, central_server=central,
        num_rounds=num_rounds, device="cuda",
    )

    for r in range(num_rounds):
        rm = orch._run_round(r)

        # Collect metrics
        losses = [m.get("train_loss", 0) for m in rm["clients"].values()]
        avg_loss = sum(losses) / len(losses) if losses else 0

        # Cache stats
        total_hits = sum(1 for m in rm["clients"].values() if m.get("cache_hit"))
        hit_rate = total_hits / max(len(rm["clients"]), 1)

        for es in edge_servers.values():
            es.end_round()

        # Evaluate AUROC periodically
        auroc, f1, acc = 0, 0, 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == num_rounds - 1:
            gm, _ = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            f1 = gm.get("f1", 0)
            acc = gm.get("accuracy", 0)
            print(f"  [{task}/CI-FL] Round {r+1}: Loss={avg_loss:.4f}, AUROC={auroc:.4f}, F1={f1:.4f}, HitRate={hit_rate:.2f}")

        comm = central.get_communication_stats()
        cs = {en: es.cache.get_stats() for en, es in edge_servers.items()}

        history["round"].append(r + 1)
        history["train_loss"].append(avg_loss)
        history["auroc"].append(auroc)
        history["f1"].append(f1)
        history["accuracy"].append(acc)
        history["comm_mb"].append(comm["total_mb_received"])
        history["cache_hit_rate"].append(hit_rate)
        history["cache_stats"].append(cs)

    # Final eval
    gm, pc = evaluate_auroc(clients, test_loaders)
    history["final_metrics"] = gm
    history["per_client_metrics"] = pc
    history["final_comm"] = central.get_communication_stats()

    return history


def run_fedavg(config, tensors, labels, cmeta, task, num_rounds):
    clients, test_loaders, _ = make_clients(config, tensors, labels, cmeta)

    history = {"round": [], "train_loss": [], "auroc": [], "f1": [], "accuracy": [], "comm_mb": []}
    global_state = None
    comm_bytes = 0

    from src.fl.communication import aggregate_lora_states

    for r in range(num_rounds):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)

        updates = []
        losses = []
        for cid, client in clients.items():
            update = client.train(r)
            updates.append(update)
            comm_bytes += update.size_bytes()
            losses.append(update.metadata.get("train_loss", 0))

        global_state = aggregate_lora_states(updates)
        avg_loss = sum(losses) / len(losses)

        auroc, f1, acc = 0, 0, 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == num_rounds - 1:
            gm, _ = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            f1 = gm.get("f1", 0)
            acc = gm.get("accuracy", 0)
            print(f"  [{task}/FedAvg] Round {r+1}: Loss={avg_loss:.4f}, AUROC={auroc:.4f}, F1={f1:.4f}")

        history["round"].append(r + 1)
        history["train_loss"].append(avg_loss)
        history["auroc"].append(auroc)
        history["f1"].append(f1)
        history["accuracy"].append(acc)
        history["comm_mb"].append(comm_bytes / (1024 * 1024))

    gm, pc = evaluate_auroc(clients, test_loaders)
    history["final_metrics"] = gm
    history["per_client_metrics"] = pc
    history["final_comm_mb"] = comm_bytes / (1024 * 1024)

    return history


def run_local_only(config, tensors, labels, cmeta, task, num_rounds):
    clients, test_loaders, _ = make_clients(config, tensors, labels, cmeta)

    history = {"round": [], "train_loss": [], "auroc": [], "f1": [], "accuracy": []}

    for r in range(num_rounds):
        losses = []
        for cid, client in clients.items():
            update = client.train(r)
            losses.append(update.metadata.get("train_loss", 0))

        avg_loss = sum(losses) / len(losses)

        auroc, f1, acc = 0, 0, 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == num_rounds - 1:
            gm, _ = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            f1 = gm.get("f1", 0)
            acc = gm.get("accuracy", 0)
            print(f"  [{task}/Local] Round {r+1}: Loss={avg_loss:.4f}, AUROC={auroc:.4f}, F1={f1:.4f}")

        history["round"].append(r + 1)
        history["train_loss"].append(avg_loss)
        history["auroc"].append(auroc)
        history["f1"].append(f1)
        history["accuracy"].append(acc)

    gm, pc = evaluate_auroc(clients, test_loaders)
    history["final_metrics"] = gm
    history["per_client_metrics"] = pc

    return history


def save_results(results, path):
    """Save results, converting non-serializable items."""
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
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
        print(f"Data: {len(tensors)} stays, {len(cmeta['clients'])} clients")
        print(f"Positive rate: {labels['label'].mean():.3f}")

        task_results = {}

        for method in METHODS:
            print(f"\n--- {method.upper()} ({NUM_ROUNDS} rounds) ---")
            set_seed(42)
            t0 = time.time()

            if method == "cifl":
                history = run_cifl(config, tensors, labels, cmeta, task, NUM_ROUNDS)
            elif method == "fedavg":
                history = run_fedavg(config, tensors, labels, cmeta, task, NUM_ROUNDS)
            elif method == "local_only":
                history = run_local_only(config, tensors, labels, cmeta, task, NUM_ROUNDS)

            elapsed = time.time() - t0
            history["elapsed_seconds"] = elapsed

            task_results[method] = history
            fm = history.get("final_metrics", {})
            print(f"\n  FINAL: AUROC={fm.get('auroc',0):.4f}, F1={fm.get('f1',0):.4f}, "
                  f"Acc={fm.get('accuracy',0):.4f}, Time={elapsed/60:.1f}min")

        all_results[task] = task_results

        # Print comparison table
        print(f"\n{'='*60}")
        print(f"COMPARISON TABLE - {task.upper()}")
        print(f"{'='*60}")
        print(f"{'Method':<15} {'AUROC':>8} {'F1':>8} {'Acc':>8} {'Comm(MB)':>10}")
        print("-" * 55)
        for method in METHODS:
            fm = task_results[method].get("final_metrics", {})
            if method == "cifl":
                comm = task_results[method].get("final_comm", {}).get("total_mb_received", 0)
            elif method == "fedavg":
                comm = task_results[method].get("final_comm_mb", 0)
            else:
                comm = 0
            print(f"{method:<15} {fm.get('auroc',0):>8.4f} {fm.get('f1',0):>8.4f} "
                  f"{fm.get('accuracy',0):>8.4f} {comm:>10.3f}")

    # Save all results
    save_results(all_results, "results/full_experiment_results.json")
    print(f"\n\nAll results saved to results/full_experiment_results.json")

    # Print final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    for task in TASKS:
        print(f"\n{task.upper()}:")
        for method in METHODS:
            fm = all_results[task][method].get("final_metrics", {})
            print(f"  {method:<15} AUROC={fm.get('auroc',0):.4f}  F1={fm.get('f1',0):.4f}")


if __name__ == "__main__":
    main()
