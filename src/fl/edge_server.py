"""
Phase 4.2: Edge Server - intermediate cache layer in CI-FL hierarchy.
"""

import torch
from typing import Dict, List, Optional

from src.fl.cache import CacheMemory
from src.fl.communication import LoRAUpdate, CacheResult, aggregate_lora_states


class EdgeServer:
    """
    Edge server acting as L1 cache in the CI-FL hierarchy.
    Receives updates from clients, processes through cache,
    and selectively forwards to central server.
    """

    def __init__(
        self,
        name: str,
        client_ids: List[str],
        cache_config: Dict,
    ):
        self.name = name
        self.client_ids = client_ids
        self.cache = CacheMemory(**cache_config)

        # Track round updates
        self.round_updates: List[LoRAUpdate] = []
        self.round_results: List[CacheResult] = []

    def receive_update(self, update: LoRAUpdate) -> CacheResult:
        """
        Process a client update through cache.
        Returns CacheResult indicating hit/miss.
        """
        result = self.cache.process_update(update)
        self.round_updates.append(update)
        self.round_results.append(result)
        return result

    def get_updates_for_central(self) -> List[LoRAUpdate]:
        """
        Get updates that should be forwarded to central server.
        Only cache misses are forwarded (write-back policy).
        """
        if self.cache.should_writeback():
            return self.cache.get_writeback_updates()
        return []

    def get_local_aggregation(self) -> Optional[Dict[str, torch.Tensor]]:
        """
        Aggregate cached updates for local model improvement.
        """
        return self.cache.get_aggregated_state()

    def apply_global_update(self, global_state: Dict[str, torch.Tensor]):
        """
        Receive aggregated update from central server.
        Update cache entries to incorporate global knowledge.
        """
        # Update all cache entries with a blend of global state
        for entry in self.cache.entries:
            for key in entry.lora_state:
                if key in global_state:
                    entry.lora_state[key] = (
                        0.5 * entry.lora_state[key] + 0.5 * global_state[key]
                    )

    def end_round(self):
        """End of round cleanup."""
        self.cache.advance_round()
        self.round_updates.clear()
        self.round_results.clear()

    def get_round_stats(self) -> Dict:
        """Get statistics for the current round."""
        hits = sum(1 for r in self.round_results if r.hit)
        misses = sum(1 for r in self.round_results if not r.hit)
        return {
            "edge_server": self.name,
            "round_hits": hits,
            "round_misses": misses,
            "round_hit_rate": hits / max(hits + misses, 1),
            **self.cache.get_stats(),
        }
