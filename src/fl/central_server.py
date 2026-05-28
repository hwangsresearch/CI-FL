"""
Phase 4.2: Central Server - global aggregation in CI-FL hierarchy.
"""

import torch
from typing import Dict, List, Optional

from src.fl.communication import LoRAUpdate, aggregate_lora_states


class CentralServer:
    """
    Central server for global aggregation.
    Only receives cache-miss updates from edge servers.
    """

    def __init__(self):
        self.global_lora_state: Optional[Dict[str, torch.Tensor]] = None
        self.round_updates: List[LoRAUpdate] = []
        self.communication_log: List[Dict] = []

    def receive_updates(self, updates: List[LoRAUpdate]):
        """Receive cache-miss updates from edge servers."""
        self.round_updates.extend(updates)

    def aggregate(self) -> Optional[Dict[str, torch.Tensor]]:
        """
        Weighted aggregation of received updates.
        Returns None if no updates received (all cache hits).
        """
        if not self.round_updates:
            return self.global_lora_state

        # Aggregate new updates
        new_state = aggregate_lora_states(self.round_updates)

        if self.global_lora_state is None:
            self.global_lora_state = new_state
        else:
            # Blend with existing global state
            momentum = 0.5
            for key in new_state:
                if key in self.global_lora_state:
                    self.global_lora_state[key] = (
                        momentum * self.global_lora_state[key]
                        + (1 - momentum) * new_state[key]
                    )
                else:
                    self.global_lora_state[key] = new_state[key]

        # Log communication
        total_bytes = sum(u.size_bytes() for u in self.round_updates)
        self.communication_log.append({
            "num_updates": len(self.round_updates),
            "total_bytes": total_bytes,
        })

        self.round_updates.clear()

        return self.global_lora_state

    def get_global_state(self) -> Optional[Dict[str, torch.Tensor]]:
        return self.global_lora_state

    def get_communication_stats(self) -> Dict:
        """Total communication cost so far."""
        total_updates = sum(e["num_updates"] for e in self.communication_log)
        total_bytes = sum(e["total_bytes"] for e in self.communication_log)
        return {
            "total_rounds_with_updates": len(self.communication_log),
            "total_updates_received": total_updates,
            "total_bytes_received": total_bytes,
            "total_mb_received": total_bytes / (1024 * 1024),
        }
