"""
Baseline: FedAvg - standard federated averaging (no cache, no hierarchy).
"""

import torch
from typing import Dict, List, Optional
from tqdm import tqdm

from src.fl.client import FLClient
from src.fl.communication import aggregate_lora_states, LoRAUpdate
from src.utils.logging import MetricsLogger


class FedAvgOrchestrator:
    """
    Standard FedAvg: all clients send updates to central every round.
    No edge servers, no cache.
    """

    def __init__(
        self,
        clients: Dict[str, FLClient],
        num_rounds: int = 100,
        logger: Optional[MetricsLogger] = None,
    ):
        self.clients = clients
        self.num_rounds = num_rounds
        self.logger = logger
        self.global_state: Optional[Dict[str, torch.Tensor]] = None
        self.communication_bytes: int = 0

    def run(self) -> Dict:
        history = {"round_metrics": [], "communication_stats": []}

        for round_num in tqdm(range(self.num_rounds), desc="FedAvg"):
            # Broadcast global state
            if self.global_state is not None:
                for client in self.clients.values():
                    client.apply_update(self.global_state)

            # Local training
            updates = []
            round_metrics = {"clients": {}}
            for client_id, client in self.clients.items():
                update = client.train(round_num)
                updates.append(update)
                self.communication_bytes += update.size_bytes()
                round_metrics["clients"][client_id] = update.metadata

            # Global aggregation
            self.global_state = aggregate_lora_states(updates)

            round_metrics["forwarded_to_central"] = len(updates)
            round_metrics["total_clients"] = len(self.clients)
            history["round_metrics"].append(round_metrics)
            history["communication_stats"].append({
                "total_bytes": self.communication_bytes,
            })

            if self.logger:
                self.logger.log(round_num, round_metrics)

        return history
