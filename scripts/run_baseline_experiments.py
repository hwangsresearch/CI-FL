"""
Additional baseline experiments:
1. HierFedAvg - Hierarchical FL without cache (isolates cache benefit)
2. Centralized - Upper bound (all data pooled)
3. Random Forwarding - Random % of updates forwarded (shows cache is smarter than random)
"""

import sys, json, time, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, average_precision_score

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.models.clinical_transformer import ClinicalTransformer
from src.models.lora_wrapper import LoRAModel, LoRAConfig
from src.data.dataset import ClinicalDataset, create_client_dataloader
from src.fl.client import FLClient
from src.fl.edge_server import EdgeServer
from src.fl.central_server import CentralServer
from src.fl.communication import LoRAUpdate, aggregate_lora_states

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


def evaluate_auroc(model, dataloader, device="cuda"):
    model.eval()
    model.to(device)
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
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


def evaluate_fl_clients(clients, test_loaders):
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


def make_fl_clients(config, tensors, labels, cmeta):
    mc, lc, fc = config["model"], config["lora"], config["fl"]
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


# ============================================================
# BASELINE 1: Centralized (upper bound)
# ============================================================
def run_centralized(config, tensors, labels, cmeta, task):
    mc, lc, fc = config["model"], config["lora"], config["fl"]

    # Pool all client data
    all_train_ids, all_val_ids, all_test_ids = [], [], []
    for info in cmeta["clients"].values():
        all_train_ids.extend(info["train_ids"])
        all_val_ids.extend(info["val_ids"])
        all_test_ids.extend(info["test_ids"])

    train_loader = create_client_dataloader(all_train_ids, tensors, labels, batch_size=fc["local_batch_size"])
    val_loader = create_client_dataloader(all_val_ids, tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
    test_loader = create_client_dataloader(all_test_ids, tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)

    model = make_model(config).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=fc["local_lr"])
    criterion = nn.BCEWithLogitsLoss()

    # Train for equivalent epochs: NUM_ROUNDS * local_epochs
    total_epochs = NUM_ROUNDS * fc["local_epochs"]
    # But cap at reasonable number
    total_epochs = min(total_epochs, 50)

    history = {"epoch": [], "auroc": [], "train_loss": []}

    for epoch in range(total_epochs):
        model.train()
        total_loss, total_samples = 0, 0
        for x, y in train_loader:
            x, y = x.to("cuda"), y.to("cuda")
            optimizer.zero_grad()
            logits = model(x).squeeze(-1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)

        avg_loss = total_loss / max(total_samples, 1)
        auroc = 0
        if (epoch + 1) % 5 == 0 or epoch == total_epochs - 1:
            gm = evaluate_auroc(model, test_loader)
            auroc = gm.get("auroc", 0)
            print(f"    [{task}/Centralized] Epoch {epoch+1}: AUROC={auroc:.4f}, Loss={avg_loss:.4f}")

        history["epoch"].append(epoch + 1)
        history["auroc"].append(auroc)
        history["train_loss"].append(avg_loss)

    gm = evaluate_auroc(model, test_loader)
    return {**history, "final_metrics": gm}


# ============================================================
# BASELINE 2: HierFedAvg (hierarchy without cache)
# ============================================================
def run_hier_fedavg(config, tensors, labels, cmeta, task):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)

    # Build edge -> client mapping from config
    edge_map = {}
    for ei in config["edge_servers"]:
        matching = [c for c in ei.get("clients", []) if c in clients]
        if matching:
            edge_map[ei["name"]] = matching

    global_state = None
    comm_bytes = 0
    history = {"round": [], "auroc": [], "train_loss": [], "comm_mb": []}

    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)

        # Local training
        all_updates = {}
        losses = []
        for cid, client in clients.items():
            update = client.train(r)
            all_updates[cid] = update
            losses.append(update.metadata.get("train_loss", 0))
            # Client -> edge communication
            comm_bytes += update.size_bytes()

        # Edge-level aggregation
        edge_updates = []
        for ename, ecl in edge_map.items():
            edge_client_updates = [all_updates[c] for c in ecl if c in all_updates]
            if edge_client_updates:
                edge_state = aggregate_lora_states(edge_client_updates)
                total_samples = sum(u.num_samples for u in edge_client_updates)
                edge_update = LoRAUpdate(
                    client_id=ename, round_num=r, lora_state=edge_state,
                    delta_vector=torch.cat([v.flatten() for v in edge_state.values()]),
                    num_samples=total_samples)
                edge_updates.append(edge_update)
                # Edge -> central communication
                comm_bytes += edge_update.size_bytes()

        # Central aggregation
        if edge_updates:
            global_state = aggregate_lora_states(edge_updates)

        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_fl_clients(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            print(f"    [{task}/HierFedAvg] Round {r+1}: AUROC={auroc:.4f}, "
                  f"Comm={comm_bytes/(1024*1024):.3f}MB")

        history["round"].append(r + 1)
        history["auroc"].append(auroc)
        history["train_loss"].append(sum(losses)/len(losses))
        history["comm_mb"].append(comm_bytes / (1024*1024))

    gm = evaluate_fl_clients(clients, test_loaders)
    return {**history, "final_metrics": gm, "final_comm_mb": comm_bytes / (1024*1024)}


# ============================================================
# BASELINE 3: Random Forwarding
# ============================================================
def run_random_forwarding(config, tensors, labels, cmeta, task, forward_rate=0.3):
    """
    Like CI-FL hierarchy, but instead of cache-based decisions,
    randomly forward X% of updates to central. Shows cache is smarter.
    """
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)

    edge_map = {}
    for ei in config["edge_servers"]:
        matching = [c for c in ei.get("clients", []) if c in clients]
        if matching:
            edge_map[ei["name"]] = matching

    global_state = None
    comm_bytes = 0
    history = {"round": [], "auroc": [], "train_loss": [], "comm_mb": [], "forward_rate": forward_rate}

    for r in range(NUM_ROUNDS):
        if global_state is not None:
            for c in clients.values():
                c.apply_update(global_state)

        all_updates = {}
        losses = []
        for cid, client in clients.items():
            update = client.train(r)
            all_updates[cid] = update
            losses.append(update.metadata.get("train_loss", 0))

        # Edge-level: randomly select which updates to forward
        forwarded_updates = []
        for ename, ecl in edge_map.items():
            edge_client_updates = [all_updates[c] for c in ecl if c in all_updates]

            # Local aggregation for edge (all clients)
            if edge_client_updates:
                edge_state = aggregate_lora_states(edge_client_updates)

            # Random forwarding decision per client
            for update in edge_client_updates:
                if random.random() < forward_rate:
                    forwarded_updates.append(update)
                    comm_bytes += update.size_bytes()

        # Central aggregation (only forwarded updates)
        if forwarded_updates:
            new_state = aggregate_lora_states(forwarded_updates)
            if global_state is None:
                global_state = new_state
            else:
                for key in new_state:
                    if key in global_state:
                        global_state[key] = 0.5 * global_state[key] + 0.5 * new_state[key]
                    else:
                        global_state[key] = new_state[key]

        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_fl_clients(clients, test_loaders)
            auroc = gm.get("auroc", 0)
            print(f"    [{task}/Random({forward_rate})] Round {r+1}: AUROC={auroc:.4f}, "
                  f"Fwd={len(forwarded_updates)}, Comm={comm_bytes/(1024*1024):.3f}MB")

        history["round"].append(r + 1)
        history["auroc"].append(auroc)
        history["train_loss"].append(sum(losses)/len(losses))
        history["comm_mb"].append(comm_bytes / (1024*1024))

    gm = evaluate_fl_clients(clients, test_loaders)
    return {**history, "final_metrics": gm, "final_comm_mb": comm_bytes / (1024*1024)}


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

        # === Centralized ===
        print(f"\n  [BASELINE] Centralized (upper bound)")
        set_seed(42)
        t0 = time.time()
        cr = run_centralized(config, tensors, labels, cmeta, task)
        cr["elapsed_min"] = (time.time() - t0) / 60
        task_results["centralized"] = cr
        print(f"  Centralized FINAL: AUROC={cr['final_metrics'].get('auroc',0):.4f}, "
              f"Time={cr['elapsed_min']:.1f}min")

        # === HierFedAvg ===
        print(f"\n  [BASELINE] HierFedAvg (hierarchy, no cache)")
        set_seed(42)
        t0 = time.time()
        hfa = run_hier_fedavg(config, tensors, labels, cmeta, task)
        hfa["elapsed_min"] = (time.time() - t0) / 60
        task_results["hier_fedavg"] = hfa
        print(f"  HierFedAvg FINAL: AUROC={hfa['final_metrics'].get('auroc',0):.4f}, "
              f"Comm={hfa['final_comm_mb']:.3f}MB, Time={hfa['elapsed_min']:.1f}min")

        # === Random Forwarding (multiple rates) ===
        task_results["random_forwarding"] = {}
        for rate in [0.1, 0.3, 0.5]:
            print(f"\n  [BASELINE] Random Forwarding (rate={rate})")
            set_seed(42)
            t0 = time.time()
            rf = run_random_forwarding(config, tensors, labels, cmeta, task, forward_rate=rate)
            rf["elapsed_min"] = (time.time() - t0) / 60
            task_results["random_forwarding"][str(rate)] = rf
            print(f"  Random({rate}) FINAL: AUROC={rf['final_metrics'].get('auroc',0):.4f}, "
                  f"Comm={rf['final_comm_mb']:.3f}MB, Time={rf['elapsed_min']:.1f}min")

        all_results[task] = task_results

        # Print summary
        print(f"\n{'='*60}")
        print(f"BASELINE SUMMARY - {task.upper()}")
        print(f"{'='*60}")
        print(f"  {'Method':<25} {'AUROC':>8} {'F1':>8} {'Comm(MB)':>10}")
        print(f"  {'-'*55}")
        print(f"  {'Centralized (upper)':<25} {cr['final_metrics'].get('auroc',0):>8.4f} "
              f"{cr['final_metrics'].get('f1',0):>8.4f} {'-':>10}")
        print(f"  {'HierFedAvg':<25} {hfa['final_metrics'].get('auroc',0):>8.4f} "
              f"{hfa['final_metrics'].get('f1',0):>8.4f} {hfa['final_comm_mb']:>10.3f}")
        for rate in ["0.1", "0.3", "0.5"]:
            rf = task_results["random_forwarding"][rate]
            print(f"  {f'Random({rate})':<25} {rf['final_metrics'].get('auroc',0):>8.4f} "
                  f"{rf['final_metrics'].get('f1',0):>8.4f} {rf['final_comm_mb']:>10.3f}")

    save_results(all_results, "results/baseline_experiment_results.json")
    print(f"\n\nResults saved to results/baseline_experiment_results.json")


if __name__ == "__main__":
    main()
