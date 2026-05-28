"""
Communication protocol: LoRA update dataclass and serialization.
"""

import torch
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class LoRAUpdate:
    """Represents a LoRA update from a client."""
    client_id: str
    round_num: int
    lora_state: Dict[str, torch.Tensor]  # layer_name -> (lora_A, lora_B)
    delta_vector: torch.Tensor            # flattened delta for cache comparison
    num_samples: int
    metadata: Dict = field(default_factory=dict)  # loss, metrics, etc.

    def size_bytes(self) -> int:
        """Compute communication cost in bytes."""
        total = 0
        for tensor in self.lora_state.values():
            total += tensor.numel() * 4  # float32
        return total


@dataclass
class CacheResult:
    """Result of cache lookup."""
    hit: bool
    forwarded: bool  # whether update is forwarded to central
    distance: float = 0.0
    matched_entry_idx: Optional[int] = None


def aggregate_lora_states(
    updates: list,
    weights: Optional[list] = None,
) -> Dict[str, torch.Tensor]:
    """
    Weighted average of LoRA states.

    Args:
        updates: list of LoRAUpdate
        weights: optional weights (default: weight by num_samples)
    """
    if not updates:
        return {}

    if weights is None:
        total_samples = sum(u.num_samples for u in updates)
        weights = [u.num_samples / total_samples for u in updates]

    # Weighted average
    keys = updates[0].lora_state.keys()
    aggregated = {}
    for key in keys:
        aggregated[key] = sum(
            w * u.lora_state[key].float()
            for w, u in zip(weights, updates)
        )

    return aggregated
