"""
Main training entry point for CI-FL and baselines.
Usage:
    python scripts/train.py --method cifl --task mortality
    python scripts/train.py --method fedavg --task mortality
    python scripts/train.py --method fedprox --task sepsis
    python scripts/train.py --method hier_fedavg --task deterioration
    python scripts/train.py --method centralized --task mortality
    python scripts/train.py --method local_only --task mortality
"""

import sys
import argparse
import pickle
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logging import MetricsLogger
from src.models.clinical_transformer import ClinicalTransformer
from src.models.lora_wrapper import LoRAModel, LoRAConfig
from src.data.dataset import create_client_dataloader
from src.fl.client import FLClient
from src.fl.edge_server import EdgeServer
from src.fl.central_server import CentralServer
from src.fl.orchestrator import FLOrchestrator
from src.fl.baselines.fedavg import FedAvgOrchestrator
from src.fl.baselines.hier_fedavg import HierFedAvgOrchestrator
from src.fl.baselines.local_only import LocalOnlyOrchestrator
from src.evaluation.metrics import evaluate_all_clients


def load_data(config, task: str):
    """Load preprocessed data."""
    processed_dir = Path(config["data"]["processed_dir"])

    # Load feature tensors
    data = np.load(str(processed_dir / "feature_tensors.npz"))
    tensors = {int(k): v for k, v in data.items()}

    # Load labels
    labels = pd.read_parquet(processed_dir / "labels" / f"{task}.parquet")

    # Load client metadata
    with open(processed_dir / "clients" / "client_metadata.pkl", "rb") as f:
        client_metadata = pickle.load(f)

    return tensors, labels, client_metadata


def create_model(config) -> ClinicalTransformer:
    """Create base model from config."""
    mc = config["model"]
    return ClinicalTransformer(
        d_input=mc["d_input"],
        d_model=mc["d_model"],
        n_layers=mc["n_layers"],
        n_heads=mc["n_heads"],
        d_ff=mc["d_ff"],
        dropout=mc["dropout"],
        max_seq_len=mc["max_seq_len"],
    )


def create_lora_model(base_model, config) -> LoRAModel:
    """Wrap base model with LoRA."""
    lc = config["lora"]
    lora_config = LoRAConfig(
        r=lc["r"],
        alpha=lc["alpha"],
        dropout=lc["dropout"],
        target_modules=lc["target_modules"],
    )
    return LoRAModel(base_model, lora_config)


def setup_clients(config, tensors, labels, client_metadata):
    """Create FL clients with data loaders."""
    fc = config["fl"]
    clients = {}
    test_loaders = {}

    for client_name, info in client_metadata["clients"].items():
        train_loader = create_client_dataloader(
            info["train_ids"], tensors, labels,
            batch_size=fc["local_batch_size"],
            shuffle=True,
        )
        val_loader = create_client_dataloader(
            info["val_ids"], tensors, labels,
            batch_size=fc["local_batch_size"],
            shuffle=False,
        )
        test_loader = create_client_dataloader(
            info["test_ids"], tensors, labels,
            batch_size=fc["local_batch_size"],
            shuffle=False,
        )

        # Each client gets its own LoRA model (shared base)
        base_model = create_model(config)
        lora_model = create_lora_model(base_model, config)

        client = FLClient(
            client_id=client_name,
            model=lora_model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=fc["local_lr"],
            local_epochs=fc["local_epochs"],
            device=config["training"]["device"],
        )

        clients[client_name] = client
        test_loaders[client_name] = test_loader

    return clients, test_loaders


def run_cifl(config, clients, test_loaders, client_metadata):
    """Run Cache-Inspired Federated Learning."""
    cc = config["cache"]
    cache_config = {
        "capacity": cc["capacity"],
        "similarity_threshold": cc["similarity_threshold"],
        "ema_alpha": cc["ema_alpha"],
        "eviction_age_weight": cc["eviction_age_weight"],
        "eviction_novelty_weight": cc["eviction_novelty_weight"],
        "sync_interval": cc["sync_interval"],
        "novelty_threshold": cc["novelty_threshold"],
        "distance_metric": cc["distance_metric"],
    }

    # Create edge servers using config mapping
    edge_servers = {}
    for edge_info in config["edge_servers"]:
        name = edge_info["name"]
        # Use the client list from config, filter to those that exist
        matching_clients = [
            cname for cname in edge_info.get("clients", [])
            if cname in clients
        ]

        if matching_clients:
            edge_servers[name] = EdgeServer(
                name=name,
                client_ids=matching_clients,
                cache_config=cache_config,
            )

    central_server = CentralServer()
    logger = MetricsLogger("results/cifl")

    base_model = create_model(config)
    lora_config = LoRAConfig(**{
        k: v for k, v in config["lora"].items()
    })

    orchestrator = FLOrchestrator(
        base_model=base_model,
        lora_config=lora_config,
        clients=clients,
        edge_servers=edge_servers,
        central_server=central_server,
        num_rounds=config["fl"]["num_rounds"],
        device=config["training"]["device"],
        logger=logger,
    )

    history = orchestrator.run()
    logger.save()

    return history


def run_fedavg(config, clients, test_loaders):
    """Run FedAvg baseline."""
    logger = MetricsLogger("results/fedavg")
    orchestrator = FedAvgOrchestrator(
        clients=clients,
        num_rounds=config["fl"]["num_rounds"],
        logger=logger,
    )
    history = orchestrator.run()
    logger.save()
    return history


def main():
    parser = argparse.ArgumentParser(description="CI-FL Training")
    parser.add_argument("--method", type=str, default="cifl",
                        choices=["cifl", "fedavg", "fedprox", "hier_fedavg",
                                 "centralized", "local_only"])
    parser.add_argument("--task", type=str, default="mortality",
                        choices=["mortality", "sepsis", "deterioration"])
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)

    device = config["training"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        config["training"]["device"] = "cpu"

    print(f"Method: {args.method}")
    print(f"Task: {args.task}")
    print(f"Device: {config['training']['device']}")

    # Load data
    tensors, labels, client_metadata = load_data(config, args.task)
    print(f"Loaded {len(tensors)} stays, {len(client_metadata['clients'])} clients")

    # Setup clients
    clients, test_loaders = setup_clients(config, tensors, labels, client_metadata)

    # Run method
    if args.method == "cifl":
        history = run_cifl(config, clients, test_loaders, client_metadata)
    elif args.method == "fedavg":
        history = run_fedavg(config, clients, test_loaders)
    elif args.method == "local_only":
        logger = MetricsLogger("results/local_only")
        orchestrator = LocalOnlyOrchestrator(clients=clients, num_rounds=config["fl"]["num_rounds"], logger=logger)
        history = orchestrator.run()
    else:
        print(f"Method {args.method} - use corresponding orchestrator")
        return

    # Save results
    result_dir = Path("results") / f"{args.method}_{args.task}"
    result_dir.mkdir(parents=True, exist_ok=True)

    with open(result_dir / "history.json", "w") as f:
        # Convert non-serializable items
        json.dump(str(history), f)

    print(f"\nResults saved to {result_dir}")


if __name__ == "__main__":
    main()
