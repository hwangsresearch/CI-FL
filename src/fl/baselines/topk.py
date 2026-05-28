"""
Baseline: Top-K Gradient Compression.
Only transmits the top K% of LoRA parameters by magnitude.
This is a standard communication-efficient FL baseline.
"""

import torch
from typing import Dict, Optional
from src.fl.communication import LoRAUpdate, aggregate_lora_states


def topk_compress(lora_state: Dict[str, torch.Tensor], ratio: float) -> Dict[str, torch.Tensor]:
    """
    Compress LoRA state by keeping only top-K% parameters by magnitude.
    Remaining parameters are set to zero.
    """
    compressed = {}
    for key, tensor in lora_state.items():
        flat = tensor.flatten()
        k = max(1, int(len(flat) * ratio))
        _, indices = torch.topk(flat.abs(), k)
        mask = torch.zeros_like(flat)
        mask[indices] = 1.0
        compressed[key] = (flat * mask).reshape(tensor.shape)
    return compressed


def topk_size_bytes(lora_state: Dict[str, torch.Tensor], ratio: float) -> int:
    """
    Compute communication cost for Top-K compressed update.
    Only counts non-zero values + their indices.
    """
    total = 0
    for tensor in lora_state.values():
        k = max(1, int(tensor.numel() * ratio))
        # Each non-zero: 4 bytes (value) + 4 bytes (index)
        total += k * 8
    return total
