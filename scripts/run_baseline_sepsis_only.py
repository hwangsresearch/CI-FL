"""
Baseline experiments - Sepsis task only (Mortality already completed).
Centralized, HierFedAvg, Random Forwarding (0.1, 0.3, 0.5)
"""

import sys, json, time, random as pyrandom
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, average_precision_score
from src.utils.config import load_config
from src.utils.seed import set_seed
from src.models.clinical_transformer import ClinicalTransformer
from src.models.lora_wrapper import LoRAModel, LoRAConfig
from src.data.dataset import create_client_dataloader
from src.fl.client import FLClient
from src.fl.communication import LoRAUpdate, aggregate_lora_states

NUM_ROUNDS = 50
EVAL_INTERVAL = 5

def load_data():
    data = np.load("data/processed/feature_tensors.npz")
    tensors = {int(k): v for k, v in data.items()}
    labels = pd.read_parquet("data/processed/labels/sepsis.parquet")
    with open("data/processed/clients/client_metadata.pkl", "rb") as f:
        cmeta = pickle.load(f)
    return tensors, labels, cmeta

def make_model(config):
    mc = config["model"]
    return ClinicalTransformer(d_input=mc["d_input"], d_model=mc["d_model"],
        n_layers=mc["n_layers"], n_heads=mc["n_heads"], d_ff=mc["d_ff"],
        dropout=mc["dropout"], max_seq_len=mc["max_seq_len"])

def make_lora(base, config):
    lc = config["lora"]
    return LoRAModel(base, LoRAConfig(r=lc["r"], alpha=lc["alpha"],
        dropout=lc["dropout"], target_modules=lc["target_modules"]))

def evaluate_auroc_model(model, dataloader):
    model.eval(); model.to("cuda")
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to("cuda")
            logits = model(x).squeeze(-1)
            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
            all_labels.extend(y.numpy())
    yt, yp = np.array(all_labels), np.array(all_probs)
    ypr = (yp >= 0.5).astype(int)
    if len(np.unique(yt)) > 1:
        return {"auroc": roc_auc_score(yt, yp), "f1": f1_score(yt, ypr, zero_division=0),
                "accuracy": accuracy_score(yt, ypr), "auprc": average_precision_score(yt, yp)}
    return {}

def evaluate_fl(clients, test_loaders):
    all_probs, all_labels = [], []
    for cid, client in clients.items():
        client.model.eval(); client.model.to("cuda")
        with torch.no_grad():
            for x, y in test_loaders[cid]:
                x = x.to("cuda")
                logits = client.model(x).squeeze(-1)
                all_probs.extend(torch.sigmoid(logits).cpu().numpy())
                all_labels.extend(y.numpy())
    yt, yp = np.array(all_labels), np.array(all_probs)
    ypr = (yp >= 0.5).astype(int)
    if len(np.unique(yt)) > 1:
        return {"auroc": roc_auc_score(yt, yp), "f1": f1_score(yt, ypr, zero_division=0),
                "accuracy": accuracy_score(yt, ypr), "auprc": average_precision_score(yt, yp)}
    return {}

def make_fl_clients(config, tensors, labels, cmeta):
    mc, lc, fc = config["model"], config["lora"], config["fl"]
    clients, test_loaders = {}, {}
    for cname, info in cmeta["clients"].items():
        bm = make_model(config); lm = make_lora(bm, config)
        trl = create_client_dataloader(info["train_ids"], tensors, labels, batch_size=fc["local_batch_size"])
        vl = create_client_dataloader(info["val_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        test_loaders[cname] = create_client_dataloader(info["test_ids"], tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
        clients[cname] = FLClient(client_id=cname, model=lm, train_loader=trl, val_loader=vl,
            lr=fc["local_lr"], local_epochs=fc["local_epochs"], device="cuda")
    return clients, test_loaders

def run_centralized(config, tensors, labels, cmeta):
    mc, fc = config["model"], config["fl"]
    all_train, all_test = [], []
    for info in cmeta["clients"].values():
        all_train.extend(info["train_ids"]); all_test.extend(info["test_ids"])
    train_loader = create_client_dataloader(all_train, tensors, labels, batch_size=fc["local_batch_size"])
    test_loader = create_client_dataloader(all_test, tensors, labels, batch_size=fc["local_batch_size"], shuffle=False)
    model = make_model(config).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=fc["local_lr"])
    criterion = nn.BCEWithLogitsLoss()
    history = {"epoch": [], "auroc": [], "train_loss": []}
    for epoch in range(50):
        model.train(); tl, ts = 0, 0
        for x, y in train_loader:
            x, y = x.to("cuda"), y.to("cuda")
            optimizer.zero_grad(); logits = model(x).squeeze(-1)
            loss = criterion(logits, y); loss.backward(); optimizer.step()
            tl += loss.item() * x.size(0); ts += x.size(0)
        auroc = 0
        if (epoch+1) % 5 == 0 or epoch == 49:
            gm = evaluate_auroc_model(model, test_loader); auroc = gm.get("auroc", 0)
            print(f"    [sepsis/Centralized] Epoch {epoch+1}: AUROC={auroc:.4f}")
        history["epoch"].append(epoch+1); history["auroc"].append(auroc); history["train_loss"].append(tl/max(ts,1))
    return {**history, "final_metrics": evaluate_auroc_model(model, test_loader)}

def run_hier_fedavg(config, tensors, labels, cmeta):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    edge_map = {}
    for ei in config["edge_servers"]:
        matching = [c for c in ei.get("clients", []) if c in clients]
        if matching: edge_map[ei["name"]] = matching
    global_state, comm = None, 0
    history = {"round": [], "auroc": [], "comm_mb": []}
    for r in range(NUM_ROUNDS):
        if global_state:
            for c in clients.values(): c.apply_update(global_state)
        all_updates = {}
        for cid, client in clients.items():
            u = client.train(r); all_updates[cid] = u; comm += u.size_bytes()
        edge_updates = []
        for ename, ecl in edge_map.items():
            eu = [all_updates[c] for c in ecl if c in all_updates]
            if eu:
                es = aggregate_lora_states(eu); ts = sum(u.num_samples for u in eu)
                edge_updates.append(LoRAUpdate(client_id=ename, round_num=r, lora_state=es,
                    delta_vector=torch.cat([v.flatten() for v in es.values()]), num_samples=ts))
                comm += edge_updates[-1].size_bytes()
        if edge_updates: global_state = aggregate_lora_states(edge_updates)
        auroc = 0
        if (r+1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS-1:
            gm = evaluate_fl(clients, test_loaders); auroc = gm.get("auroc", 0)
            print(f"    [sepsis/HierFedAvg] Round {r+1}: AUROC={auroc:.4f}")
        history["round"].append(r+1); history["auroc"].append(auroc); history["comm_mb"].append(comm/(1024*1024))
    return {**history, "final_metrics": evaluate_fl(clients, test_loaders), "final_comm_mb": comm/(1024*1024)}

def run_random(config, tensors, labels, cmeta, rate):
    clients, test_loaders = make_fl_clients(config, tensors, labels, cmeta)
    edge_map = {}
    for ei in config["edge_servers"]:
        matching = [c for c in ei.get("clients", []) if c in clients]
        if matching: edge_map[ei["name"]] = matching
    global_state, comm = None, 0
    history = {"round": [], "auroc": [], "comm_mb": []}
    for r in range(NUM_ROUNDS):
        if global_state:
            for c in clients.values(): c.apply_update(global_state)
        all_updates = {}
        for cid, client in clients.items(): u = client.train(r); all_updates[cid] = u
        fwd = []
        for ename, ecl in edge_map.items():
            for c in ecl:
                if c in all_updates and pyrandom.random() < rate:
                    fwd.append(all_updates[c]); comm += all_updates[c].size_bytes()
        if fwd:
            ns = aggregate_lora_states(fwd)
            if global_state is None: global_state = ns
            else:
                for k in ns:
                    if k in global_state: global_state[k] = 0.5*global_state[k] + 0.5*ns[k]
                    else: global_state[k] = ns[k]
        auroc = 0
        if (r+1) % EVAL_INTERVAL == 0 or r == NUM_ROUNDS-1:
            gm = evaluate_fl(clients, test_loaders); auroc = gm.get("auroc", 0)
            print(f"    [sepsis/Random({rate})] Round {r+1}: AUROC={auroc:.4f}")
        history["round"].append(r+1); history["auroc"].append(auroc); history["comm_mb"].append(comm/(1024*1024))
    return {**history, "final_metrics": evaluate_fl(clients, test_loaders), "final_comm_mb": comm/(1024*1024)}

def save_results(results, path):
    def conv(o):
        if isinstance(o,(np.integer,)): return int(o)
        if isinstance(o,(np.floating,)): return float(o)
        if isinstance(o,np.ndarray): return o.tolist()
        if isinstance(o,dict): return {k:conv(v) for k,v in o.items()}
        if isinstance(o,list): return [conv(v) for v in o]
        return o
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path,"w") as f: json.dump(conv(results), f, indent=2)

def main():
    config = load_config("configs/default.yaml")
    tensors, labels, cmeta = load_data()
    print(f"SEPSIS BASELINES - {len(tensors)} stays, positive rate: {labels['label'].mean():.3f}")
    results = {}

    print("\n  [1] Centralized"); set_seed(42)
    t0=time.time(); cr=run_centralized(config,tensors,labels,cmeta); cr["time"]=( time.time()-t0)/60
    results["centralized"]=cr; print(f"  FINAL: AUROC={cr['final_metrics'].get('auroc',0):.4f}")

    print("\n  [2] HierFedAvg"); set_seed(42)
    t0=time.time(); hf=run_hier_fedavg(config,tensors,labels,cmeta); hf["time"]=(time.time()-t0)/60
    results["hier_fedavg"]=hf; print(f"  FINAL: AUROC={hf['final_metrics'].get('auroc',0):.4f}")

    results["random"]={}
    for rate in [0.1,0.3,0.5]:
        print(f"\n  [3] Random({rate})"); set_seed(42)
        t0=time.time(); rf=run_random(config,tensors,labels,cmeta,rate); rf["time"]=(time.time()-t0)/60
        results["random"][str(rate)]=rf; print(f"  FINAL: AUROC={rf['final_metrics'].get('auroc',0):.4f}")

    save_results(results, "results/baseline_sepsis_results.json")
    print("\nSaved to results/baseline_sepsis_results.json")

if __name__=="__main__": main()
