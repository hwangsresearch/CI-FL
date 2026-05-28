"""
Baseline: FedPAQ (Federated Learning with Periodic Averaging and Quantization).

Reference: Reisizadeh et al., "FedPAQ: A Communication-Efficient Federated Learning
Method with Periodic Averaging and Quantization", AISTATS 2020.

Implements stochastic uniform quantization of LoRA updates before transmission.
Each parameter is quantized to s levels, reducing communication from 32 bits
to log2(s) + 1 bits per parameter.
"""

import torch
import math
from typing import Dict, Tuple


def stochastic_quantize(
    tensor: torch.Tensor,
    num_levels: int = 8,
) -> Tuple[torch.Tensor, float, float]:
    """
    Stochastic uniform quantization.

    Maps tensor values to `num_levels` discrete levels in [min, max].
    Each value is randomly rounded to one of two nearest levels,
    with probability proportional to distance (unbiased estimator).

    Returns:
        quantized: Tensor with quantized values (still float for computation)
        scale: (max - min) of original tensor
        min_val: minimum value of original tensor
    """
    if tensor.numel() == 0:
        return tensor, 0.0, 0.0

    min_val = tensor.min().item()
    max_val = tensor.max().item()
    scale = max_val - min_val

    if scale == 0:
        return torch.zeros_like(tensor), 0.0, min_val

    # Normalize to [0, 1]
    normalized = (tensor - min_val) / scale

    # Scale to [0, num_levels - 1]
    scaled = normalized * (num_levels - 1)

    # Stochastic rounding
    lower = scaled.floor()
    upper = lower + 1
    prob_upper = scaled - lower  # probability of rounding up

    rand = torch.rand_like(scaled)
    quantized_idx = torch.where(rand < prob_upper, upper, lower)
    quantized_idx = quantized_idx.clamp(0, num_levels - 1)

    # Dequantize back to original scale
    quantized = (quantized_idx / (num_levels - 1)) * scale + min_val

    return quantized, scale, min_val


def quantize_lora_state(
    lora_state: Dict[str, torch.Tensor],
    num_levels: int = 8,
) -> Dict[str, torch.Tensor]:
    """
    Apply stochastic quantization to all tensors in a LoRA state dict.
    Returns dequantized tensors (for direct use in aggregation).
    """
    quantized = {}
    for key, tensor in lora_state.items():
        q_tensor, _, _ = stochastic_quantize(tensor, num_levels)
        quantized[key] = q_tensor
    return quantized


def fedpaq_size_bytes(
    lora_state: Dict[str, torch.Tensor],
    num_levels: int = 8,
) -> int:
    """
    Compute communication cost for FedPAQ quantized update.

    Each parameter needs ceil(log2(num_levels)) bits for the quantized index,
    plus 8 bytes overhead per tensor (min_val + scale as float32).
    """
    bits_per_param = math.ceil(math.log2(num_levels))
    total_bits = 0
    overhead_bytes = 0

    for tensor in lora_state.values():
        total_bits += tensor.numel() * bits_per_param
        overhead_bytes += 8  # min_val (4 bytes) + scale (4 bytes)

    return math.ceil(total_bits / 8) + overhead_bytes
