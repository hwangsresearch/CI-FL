"""
Cache Component Ablation Study.

Ablates 3 key cache design choices:
1. Distance metric: cosine (default) vs L2 vs L1
2. EMA alpha: 0.1, 0.3 (default), 0.5, 0.7
3. Eviction policy: age-only, novelty-only, combined (default)

Single seed (42), tau=0.15, Mortality task.
Shows design choices matter and are justified.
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
TASK = "mortality"
TAU = 0.15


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


def run_cifl_with_config(config, tensors, labels, cmeta, cache_override):
    """Run CI-FL with an overridden cache config."""
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    cc = config["cache"]
    cache_cfg = {
        "capacity": cc["capacity"],
        "similarity_threshold": TAU,
        "ema_alpha": cc["ema_alpha"],
        "eviction_age_weight": cc["eviction_age_weight"],
        "eviction_novelty_weight": cc["eviction_novelty_weight"],
        "sync_interval": cc["sync_interval"],
        "novelty_threshold": cc["novelty_threshold"],
        "distance_metric": cc["distance_metric"],
    }
    cache_cfg.update(cache_override)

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

    total_hits = 0
    total_updates = 0

    for r in range(NUM_ROUNDS):
        gs = central.get_global_state()
        if gs is not None:
            for c in clients.values():
                c.apply_update(gs)
        for cid, client in clients.items():
            update = client.train(r)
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
    avg_hit_rate = total_hits / total_updates if total_updates > 0 else 0
    return {
        "final_metrics": gm,
        "final_comm_mb": comm["total_mb_received"],
        "avg_hit_rate": avg_hit_rate,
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
    tensors, labels, cmeta = load_data(TASK)
    results = {}

    # ============================================================
    # ABLATION 1: Distance Metric
    # ============================================================
    print(f"\n{'='*60}")
    print(f"ABLATION 1: Distance Metric ({TASK.upper()}, tau={TAU})")
    print(f"{'='*60}")
    results["distance_metric"] = {}
    for metric in ["cosine", "l2", "l1"]:
        print(f"\n  metric = {metric}")
        set_seed(SEED)
        t0 = time.time()
        r = run_cifl_with_config(config, tensors, labels, cmeta, {"distance_metric": metric})
        elapsed = (time.time() - t0) / 60
        results["distance_metric"][metric] = {
            "auroc": r["final_metrics"].get("auroc", 0),
            "f1": r["final_metrics"].get("f1", 0),
            "comm_mb": r["final_comm_mb"],
            "avg_hit_rate": r["avg_hit_rate"],
            "elapsed_min": elapsed,
        }
        print(f"    {metric}: AUROC={r['final_metrics'].get('auroc',0):.4f}, "
              f"Comm={r['final_comm_mb']:.3f}MB, HitRate={r['avg_hit_rate']:.3f}, "
              f"Time={elapsed:.1f}min")

    # ============================================================
    # ABLATION 2: EMA Alpha
    # ============================================================
    print(f"\n{'='*60}")
    print(f"ABLATION 2: EMA Alpha ({TASK.upper()}, tau={TAU})")
    print(f"{'='*60}")
    results["ema_alpha"] = {}
    for alpha in [0.1, 0.3, 0.5, 0.7]:
        print(f"\n  ema_alpha = {alpha}")
        set_seed(SEED)
        t0 = time.time()
        r = run_cifl_with_config(config, tensors, labels, cmeta, {"ema_alpha": alpha})
        elapsed = (time.time() - t0) / 60
        results["ema_alpha"][str(alpha)] = {
            "auroc": r["final_metrics"].get("auroc", 0),
            "f1": r["final_metrics"].get("f1", 0),
            "comm_mb": r["final_comm_mb"],
            "avg_hit_rate": r["avg_hit_rate"],
            "elapsed_min": elapsed,
        }
        print(f"    alpha={alpha}: AUROC={r['final_metrics'].get('auroc',0):.4f}, "
              f"Comm={r['final_comm_mb']:.3f}MB, HitRate={r['avg_hit_rate']:.3f}, "
              f"Time={elapsed:.1f}min")

    # ============================================================
    # ABLATION 3: Eviction Policy (age vs novelty weights)
    # ============================================================
    print(f"\n{'='*60}")
    print(f"ABLATION 3: Eviction Policy ({TASK.upper()}, tau={TAU})")
    print(f"{'='*60}")
    results["eviction"] = {}
    eviction_configs = [
        ("age_only", {"eviction_age_weight": 1.0, "eviction_novelty_weight": 0.0}),
        ("novelty_only", {"eviction_age_weight": 0.0, "eviction_novelty_weight": 1.0}),
        ("balanced", {"eviction_age_weight": 0.5, "eviction_novelty_weight": 0.5}),
        ("default", {"eviction_age_weight": 0.7, "eviction_novelty_weight": 0.3}),
    ]
    for name, cfg in eviction_configs:
        print(f"\n  policy = {name} ({cfg})")
        set_seed(SEED)
        t0 = time.time()
        r = run_cifl_with_config(config, tensors, labels, cmeta, cfg)
        elapsed = (time.time() - t0) / 60
        results["eviction"][name] = {
            "config": cfg,
            "auroc": r["final_metrics"].get("auroc", 0),
            "f1": r["final_metrics"].get("f1", 0),
            "comm_mb": r["final_comm_mb"],
            "avg_hit_rate": r["avg_hit_rate"],
            "elapsed_min": elapsed,
        }
        print(f"    {name}: AUROC={r['final_metrics'].get('auroc',0):.4f}, "
              f"Comm={r['final_comm_mb']:.3f}MB, HitRate={r['avg_hit_rate']:.3f}, "
              f"Time={elapsed:.1f}min")

    # Summary
    print(f"\n{'='*60}")
    print(f"CACHE ABLATION SUMMARY ({TASK.upper()})")
    print(f"{'='*60}")

    print(f"\n  Distance Metric:")
    print(f"  {'Metric':<10} {'AUROC':>8} {'Comm(MB)':>10} {'HitRate':>8}")
    for k, v in results["distance_metric"].items():
        print(f"  {k:<10} {v['auroc']:>8.4f} {v['comm_mb']:>10.3f} {v['avg_hit_rate']:>8.3f}")

    print(f"\n  EMA Alpha:")
    print(f"  {'Alpha':<10} {'AUROC':>8} {'Comm(MB)':>10} {'HitRate':>8}")
    for k, v in results["ema_alpha"].items():
        print(f"  {k:<10} {v['auroc']:>8.4f} {v['comm_mb']:>10.3f} {v['avg_hit_rate']:>8.3f}")

    print(f"\n  Eviction Policy:")
    print(f"  {'Policy':<15} {'AUROC':>8} {'Comm(MB)':>10} {'HitRate':>8}")
    for k, v in results["eviction"].items():
        print(f"  {k:<15} {v['auroc']:>8.4f} {v['comm_mb']:>10.3f} {v['avg_hit_rate']:>8.3f}")

    save_results(results, "results/cache_ablation_results.json")
    print(f"\nResults saved to results/cache_ablation_results.json")


if __name__ == "__main__":
    main()
