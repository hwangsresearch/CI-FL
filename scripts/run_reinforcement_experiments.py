"""
ICDM Reinforcement Experiments:
1. Multi-seed (42, 123, 456) for CI-FL(tau=0.15), FedAvg, Local Only
2. Top-K gradient compression baseline (K=10%, 30%, 50%)
3. Cache hit rate analysis (what gets forwarded and when)
4. N=6 scalability failure analysis
All on Mortality + Sepsis, 50 rounds.
"""

import sys, json, time, copy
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


def make_fl_clients(config, tensors, labels, cmeta, client_subset=None):
    mc, lc, fc = config["model"], config["lora"], config["fl"]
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


# ============================================================
# METHOD RUNNERS
# ============================================================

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

    history = {"round": [], "auroc": [], "cache_hit_rate": [], "comm_mb": [],
               "miss_details": []}

    for r in range(NUM_ROUNDS):
        gs = central.get_global_state()
        if gs is not None:
            for c in clients.values():
                c.apply_update(gs)

        hits, misses_this_round = 0, []
        for cid, client in clients.items():
            update = client.train(r)
            result = edge_servers[client_to_edge[cid]].receive_update(update)
            if result.hit:
                hits += 1
            else:
                misses_this_round.append({"client": cid, "distance": result.distance})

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

        hit_rate = hits / len(clients)
        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)

        history["round"].append(r + 1)
        history["auroc"].append(auroc)
        history["cache_hit_rate"].append(hit_rate)
        history["comm_mb"].append(central.get_communication_stats()["total_mb_received"])
        history["miss_details"].append(misses_this_round)

    gm = evaluate_auroc(clients, test_loaders)
    comm = central.get_communication_stats()
    return {"final_metrics": gm, "final_comm_mb": comm["total_mb_received"],
            "history": history}


def run_fedavg(config, tensors, labels, cmeta):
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
            updates.append(update)
            comm_bytes += update.size_bytes()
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


def run_local_only(config, tensors, labels, cmeta):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    history = {"round": [], "auroc": []}

    for r in range(NUM_ROUNDS):
        for cid, client in clients.items():
            client.train(r)
        auroc = 0
        if (r + 1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS - 1:
            gm = evaluate_auroc(clients, test_loaders)
            auroc = gm.get("auroc", 0)
        history["round"].append(r + 1)
        history["auroc"].append(auroc)

    gm = evaluate_auroc(clients, test_loaders)
    return {"final_metrics": gm, "final_comm_mb": 0, "history": history}


def run_topk(config, tensors, labels, cmeta, ratio=0.3):
    """FedAvg with Top-K gradient compression."""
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
            # Compress the LoRA state
            compressed_state = topk_compress(update.lora_state, ratio)
            compressed_update = LoRAUpdate(
                client_id=update.client_id, round_num=update.round_num,
                lora_state=compressed_state, delta_vector=update.delta_vector,
                num_samples=update.num_samples, metadata=update.metadata)
            updates.append(compressed_update)
            comm_bytes += topk_size_bytes(update.lora_state, ratio)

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


# ============================================================
# EXPERIMENT 1: Multi-seed
# ============================================================

def run_multi_seed(config, tensors, labels, cmeta, task):
    print(f"\n  [MULTI-SEED] {task.upper()}")
    results = {}

    methods = {
        "cifl_0.15": lambda: run_cifl(config, tensors, labels, cmeta, tau=0.15),
        "fedavg": lambda: run_fedavg(config, tensors, labels, cmeta),
        "local_only": lambda: run_local_only(config, tensors, labels, cmeta),
        "topk_0.1": lambda: run_topk(config, tensors, labels, cmeta, ratio=0.1),
        "topk_0.3": lambda: run_topk(config, tensors, labels, cmeta, ratio=0.3),
        "topk_0.5": lambda: run_topk(config, tensors, labels, cmeta, ratio=0.5),
    }

    for method_name, runner in methods.items():
        seed_results = []
        for seed in SEEDS:
            set_seed(seed)
            t0 = time.time()
            r = runner()
            elapsed = (time.time() - t0) / 60
            auroc = r["final_metrics"].get("auroc", 0)
            f1 = r["final_metrics"].get("f1", 0)
            comm = r.get("final_comm_mb", 0)
            seed_results.append({
                "seed": seed, "auroc": auroc, "f1": f1,
                "comm_mb": comm, "elapsed_min": elapsed,
                "history": r.get("history", {}),
            })
            print(f"    [{task}/{method_name}] seed={seed}: "
                  f"AUROC={auroc:.4f}, F1={f1:.4f}, Comm={comm:.3f}MB, "
                  f"Time={elapsed:.1f}min")

        # Compute statistics
        aurocs = [s["auroc"] for s in seed_results]
        f1s = [s["f1"] for s in seed_results]
        comms = [s["comm_mb"] for s in seed_results]

        results[method_name] = {
            "seeds": seed_results,
            "auroc_mean": np.mean(aurocs),
            "auroc_std": np.std(aurocs),
            "f1_mean": np.mean(f1s),
            "f1_std": np.std(f1s),
            "comm_mean": np.mean(comms),
        }
        print(f"    [{task}/{method_name}] AUROC: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}")

    # Statistical tests: CI-FL vs FedAvg
    cifl_aurocs = [s["auroc"] for s in results["cifl_0.15"]["seeds"]]
    fedavg_aurocs = [s["auroc"] for s in results["fedavg"]["seeds"]]

    if len(cifl_aurocs) >= 3:
        t_stat, p_value = stats.ttest_rel(cifl_aurocs, fedavg_aurocs)
        w_stat, w_pvalue = stats.wilcoxon(cifl_aurocs, fedavg_aurocs) if len(cifl_aurocs) >= 5 else (0, 1.0)
        results["stat_tests"] = {
            "paired_ttest": {"t_stat": float(t_stat), "p_value": float(p_value)},
            "wilcoxon": {"w_stat": float(w_stat), "p_value": float(w_pvalue)},
        }
        print(f"    Paired t-test (CI-FL vs FedAvg): t={t_stat:.4f}, p={p_value:.4f}")

    return results


# ============================================================
# EXPERIMENT 2: Cache hit analysis
# ============================================================

def run_cache_analysis(config, tensors, labels, cmeta, task):
    """Detailed analysis of what gets forwarded and when."""
    print(f"\n  [CACHE ANALYSIS] {task.upper()}")
    set_seed(42)
    result = run_cifl(config, tensors, labels, cmeta, tau=0.15)

    # Analyze miss patterns
    miss_details = result["history"]["miss_details"]
    analysis = {
        "rounds_with_misses": [],
        "miss_clients_per_round": [],
        "total_misses_by_client": {},
    }

    for r, misses in enumerate(miss_details):
        if misses:
            analysis["rounds_with_misses"].append(r + 1)
            analysis["miss_clients_per_round"].append(len(misses))
            for m in misses:
                cid = m["client"]
                if cid not in analysis["total_misses_by_client"]:
                    analysis["total_misses_by_client"][cid] = 0
                analysis["total_misses_by_client"][cid] += 1

    analysis["total_rounds_with_misses"] = len(analysis["rounds_with_misses"])
    analysis["total_rounds"] = NUM_ROUNDS
    analysis["last_miss_round"] = max(analysis["rounds_with_misses"]) if analysis["rounds_with_misses"] else 0

    # Per-phase AUROC analysis
    hit_rates = result["history"]["cache_hit_rate"]
    aurocs = result["history"]["auroc"]
    eval_aurocs = [(r, a) for r, a in zip(result["history"]["round"], aurocs) if a > 0]

    analysis["phase_analysis"] = {
        "miss_phase_rounds": [r for r, hr in zip(range(1, NUM_ROUNDS+1), hit_rates) if hr < 1.0],
        "hit_phase_rounds": [r for r, hr in zip(range(1, NUM_ROUNDS+1), hit_rates) if hr >= 1.0],
    }

    print(f"    Total rounds with misses: {analysis['total_rounds_with_misses']}/{NUM_ROUNDS}")
    print(f"    Last miss at round: {analysis['last_miss_round']}")
    print(f"    Misses by client: {analysis['total_misses_by_client']}")

    return {**result, "cache_analysis": analysis}


# ============================================================
# EXPERIMENT 3: N=6 analysis
# ============================================================

SCALE_CONFIGS = {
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
    "6_alt": {  # Alternative grouping to test if N=6 failure is grouping-dependent
        "Edge-Medical": ["Medical_Intensive_Care_Unit_MICU", "Medical_Surgical_Intensive_Care_Unit_MICU_SICU"],
        "Edge-Surgical": ["Surgical_Intensive_Care_Unit_SICU", "Cardiac_Vascular_Intensive_Care_Unit_CVICU"],
        "Edge-Neuro": ["Neuro_Intermediate", "Neuro_Stepdown"],
    },
    9: None,  # all clients
}


def run_n6_analysis(config, tensors, labels, cmeta, task):
    """Test multiple N=6 configurations to understand the failure."""
    print(f"\n  [N=6 ANALYSIS] {task.upper()}")
    results = {}

    for config_name in ["6", "6_alt"]:
        edge_map = SCALE_CONFIGS[config_name if config_name != "6" else 6]
        client_subset = [c for cl in edge_map.values() for c in cl]

        for method_name, tau in [("cifl", 0.15), ("fedavg", None)]:
            set_seed(42)
            if method_name == "cifl":
                cc = config["cache"]
                cache_cfg = {
                    "capacity": cc["capacity"], "similarity_threshold": tau,
                    "ema_alpha": cc["ema_alpha"],
                    "eviction_age_weight": cc["eviction_age_weight"],
                    "eviction_novelty_weight": cc["eviction_novelty_weight"],
                    "sync_interval": cc["sync_interval"],
                    "novelty_threshold": cc["novelty_threshold"],
                    "distance_metric": cc["distance_metric"],
                }
                clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta, client_subset)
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

                gm = evaluate_auroc(clients, test_loaders)
            else:
                clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta, client_subset)
                global_state = None
                for r in range(NUM_ROUNDS):
                    if global_state is not None:
                        for c in clients.values():
                            c.apply_update(global_state)
                    updates = []
                    for cid, client in clients.items():
                        updates.append(client.train(r))
                    global_state = aggregate_lora_states(updates)
                gm = evaluate_auroc(clients, test_loaders)

            key = f"{config_name}_{method_name}"
            results[key] = {"auroc": gm.get("auroc", 0), "f1": gm.get("f1", 0),
                           "clients": client_subset, "config": config_name}
            print(f"    [{task}/N=6 {config_name}/{method_name}]: AUROC={gm.get('auroc',0):.4f}")

    return results


# ============================================================
# MAIN
# ============================================================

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

        # EXP 1: Multi-seed
        task_results["multi_seed"] = run_multi_seed(config, tensors, labels, cmeta, task)

        # EXP 2: Cache analysis
        task_results["cache_analysis"] = run_cache_analysis(config, tensors, labels, cmeta, task)

        # EXP 3: N=6 analysis
        task_results["n6_analysis"] = run_n6_analysis(config, tensors, labels, cmeta, task)

        all_results[task] = task_results

        # Print summary
        print(f"\n{'='*60}")
        print(f"MULTI-SEED SUMMARY - {task.upper()}")
        print(f"{'='*60}")
        print(f"  {'Method':<15} {'AUROC':>16} {'F1':>16} {'Comm(MB)':>10}")
        print(f"  {'-'*60}")
        for mname in ["cifl_0.15", "fedavg", "local_only", "topk_0.1", "topk_0.3", "topk_0.5"]:
            r = task_results["multi_seed"][mname]
            print(f"  {mname:<15} {r['auroc_mean']:.4f} +/- {r['auroc_std']:.4f}  "
                  f"{r['f1_mean']:.4f} +/- {r['f1_std']:.4f}  {r['comm_mean']:>10.3f}")

    save_results(all_results, "results/reinforcement_results.json")
    print(f"\n\nAll results saved to results/reinforcement_results.json")


if __name__ == "__main__":
    main()
