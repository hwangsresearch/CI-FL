"""
Phase 4.2: FL Orchestrator - manages the 3-tier training loop.
"""

import torch
import copy
from typing import Dict, List, Optional
from tqdm import tqdm

from src.models.clinical_transformer import ClinicalTransformer
from src.models.lora_wrapper import LoRAModel, LoRAConfig
from src.fl.client import FLClient
from src.fl.edge_server import EdgeServer
from src.fl.central_server import CentralServer
from src.fl.communication import LoRAUpdate
from src.utils.logging import MetricsLogger


class FLOrchestrator:
    """
    Orchestrates the CI-FL training loop:
    1. Central broadcasts global model to edges
    2. Edges distribute to clients
    3. Clients train locally (LoRA)
    4. Clients send updates to their edge server
    5. Edge servers process via cache (hit/miss)
    6. Cache misses forwarded to central
    7. Central aggregates and updates global model
    """

    def __init__(
        self,
        base_model: ClinicalTransformer,
        lora_config: LoRAConfig,
        clients: Dict[str, FLClient],
        edge_servers: Dict[str, EdgeServer],
        central_server: CentralServer,
        num_rounds: int = 100,
        device: str = "cuda",
        logger: Optional[MetricsLogger] = None,
    ):
        self.base_model = base_model
        self.lora_config = lora_config
        self.clients = clients
        self.edge_servers = edge_servers
        self.central_server = central_server
        self.num_rounds = num_rounds
        self.device = device
        self.logger = logger

        # Map client_id -> edge_server_name
        self.client_to_edge: Dict[str, str] = {}
        for edge_name, edge in edge_servers.items():
            for cid in edge.client_ids:
                self.client_to_edge[cid] = edge_name

    def run(self) -> Dict:
        """Run the full CI-FL training loop."""
        history = {
            "round_metrics": [],
            "cache_stats": [],
            "communication_stats": [],
        }

        for round_num in tqdm(range(self.num_rounds), desc="FL Rounds"):
            round_metrics = self._run_round(round_num)
            history["round_metrics"].append(round_metrics)

            # Collect cache stats
            cache_stats = {}
            for edge_name, edge in self.edge_servers.items():
                cache_stats[edge_name] = edge.get_round_stats()
            history["cache_stats"].append(cache_stats)

            # Communication stats
            history["communication_stats"].append(
                self.central_server.get_communication_stats()
            )

            if self.logger:
                self.logger.log(round_num, {
                    "metrics": round_metrics,
                    "cache": cache_stats,
                })

            # Log periodically
            if (round_num + 1) % 10 == 0:
                self._print_round_summary(round_num, round_metrics, cache_stats)

        return history

    def _run_round(self, round_num: int) -> Dict:
        """Execute a single FL round."""
        round_metrics = {"clients": {}}

        # Step 1-2: Broadcast global state to all clients
        global_state = self.central_server.get_global_state()
        if global_state is not None:
            for client in self.clients.values():
                client.apply_update(global_state)

        # Step 3-4: Local training + send to edge
        for client_id, client in self.clients.items():
            update = client.train(round_num)

            # Step 4: Send to edge server
            edge_name = self.client_to_edge[client_id]
            edge = self.edge_servers[edge_name]
            cache_result = edge.receive_update(update)

            round_metrics["clients"][client_id] = {
                **update.metadata,
                "cache_hit": cache_result.hit,
                "cache_distance": cache_result.distance,
            }

        # Step 5-6: Edge servers forward cache misses to central
        total_forwarded = 0
        for edge_name, edge in self.edge_servers.items():
            miss_updates = edge.get_updates_for_central()
            if miss_updates:
                self.central_server.receive_updates(miss_updates)
                total_forwarded += len(miss_updates)

        # Step 7: Central aggregation
        self.central_server.aggregate()

        # Broadcast global update back to edges
        global_state = self.central_server.get_global_state()
        if global_state is not None:
            for edge in self.edge_servers.values():
                edge.apply_global_update(global_state)

        # End round
        for edge in self.edge_servers.values():
            edge.end_round()

        round_metrics["forwarded_to_central"] = total_forwarded
        round_metrics["total_clients"] = len(self.clients)

        return round_metrics

    def _print_round_summary(self, round_num: int, metrics: Dict, cache_stats: Dict):
        """Print a summary of the round."""
        avg_loss = 0
        n = 0
        for cid, cm in metrics["clients"].items():
            if "train_loss" in cm:
                avg_loss += cm["train_loss"]
                n += 1

        avg_loss = avg_loss / max(n, 1)
        hits = sum(
            1 for cm in metrics["clients"].values() if cm.get("cache_hit")
        )
        total = len(metrics["clients"])

        print(
            f"\n[Round {round_num + 1}/{self.num_rounds}] "
            f"Avg Loss: {avg_loss:.4f} | "
            f"Cache Hit Rate: {hits}/{total} ({hits/max(total,1):.1%}) | "
            f"Forwarded: {metrics['forwarded_to_central']}"
        )

        for edge_name, stats in cache_stats.items():
            print(
                f"  {edge_name}: occupancy={stats['occupancy']:.1%}, "
                f"hits={stats['round_hits']}, misses={stats['round_misses']}"
            )
