"""
Baseline: Hierarchical FedAvg - edge servers aggregate locally then forward ALL to central.
No cache mechanism. Isolates the benefit of caching.
"""

import torch
from typing import Dict, List, Optional
from tqdm import tqdm

from src.fl.client import FLClient
from src.fl.communication import aggregate_lora_states, LoRAUpdate
from src.utils.logging import MetricsLogger


class HierFedAvgOrchestrator:
    """
    Hierarchical FL without cache:
    1. Clients train locally
    2. Edge servers aggregate their clients' updates
    3. Edge servers forward aggregated update to central
    4. Central aggregates edge updates
    """

    def __init__(
        self,
        clients: Dict[str, FLClient],
        edge_client_map: Dict[str, List[str]],  # edge_name -> [client_ids]
        num_rounds: int = 100,
        logger: Optional[MetricsLogger] = None,
    ):
        self.clients = clients
        self.edge_client_map = edge_client_map
        self.num_rounds = num_rounds
        self.logger = logger
        self.global_state: Optional[Dict[str, torch.Tensor]] = None
        self.communication_bytes: int = 0

    def run(self) -> Dict:
        history = {"round_metrics": []}

        for round_num in tqdm(range(self.num_rounds), desc="HierFedAvg"):
            # Broadcast
            if self.global_state is not None:
                for client in self.clients.values():
                    client.apply_update(self.global_state)

            # Local training per edge group
            edge_updates = []
            round_metrics = {"clients": {}}

            for edge_name, client_ids in self.edge_client_map.items():
                edge_client_updates = []
                for cid in client_ids:
                    if cid not in self.clients:
                        continue
                    update = self.clients[cid].train(round_num)
                    edge_client_updates.append(update)
                    # Client -> edge communication
                    self.communication_bytes += update.size_bytes()
                    round_metrics["clients"][cid] = update.metadata

                if edge_client_updates:
                    # Edge aggregation
                    edge_state = aggregate_lora_states(edge_client_updates)
                    total_samples = sum(u.num_samples for u in edge_client_updates)

                    edge_update = LoRAUpdate(
                        client_id=edge_name,
                        round_num=round_num,
                        lora_state=edge_state,
                        delta_vector=torch.cat([v.flatten() for v in edge_state.values()]),
                        num_samples=total_samples,
                    )
                    edge_updates.append(edge_update)
                    # Edge -> central communication
                    self.communication_bytes += edge_update.size_bytes()

            # Central aggregation
            if edge_updates:
                self.global_state = aggregate_lora_states(edge_updates)

            round_metrics["forwarded_to_central"] = len(edge_updates)
            history["round_metrics"].append(round_metrics)

        return history
