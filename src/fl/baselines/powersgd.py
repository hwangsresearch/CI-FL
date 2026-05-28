"""
Baseline: PowerSGD — Low-rank gradient compression.

Reference: Vogels et al., "PowerSGD: Practical Low-Rank Gradient Compression for
Distributed Optimization", NeurIPS 2019.

Approximates a gradient matrix G (m x n) as P @ Q^T where:
- P is (m x r), Q is (n x r), r << min(m, n)
- Uses power iteration with orthogonalization

Communication cost: (m + n) * r * 4 bytes (vs m * n * 4 for uncompressed).

For LoRA updates we apply PowerSGD per 2-D tensor.
1-D tensors (biases) are sent uncompressed.
"""

import torch
import math
from typing import Dict, Tuple


def _orthogonalize(matrix: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """In-place QR-style orthogonalization (Gram-Schmidt)."""
    n, r = matrix.shape
    for i in range(r):
        col = matrix[:, i]
        # Orthogonalize against previous columns
        for j in range(i):
            dot = torch.dot(col, matrix[:, j])
            col = col - dot * matrix[:, j]
        norm = col.norm()
        if norm < eps:
            matrix[:, i] = torch.randn_like(col)
            matrix[:, i] /= matrix[:, i].norm() + eps
        else:
            matrix[:, i] = col / norm
    return matrix


def powersgd_compress(
    tensor: torch.Tensor,
    rank: int = 2,
    q_init: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compress a 2-D tensor to (P, Q) such that tensor ≈ P @ Q^T.

    Args:
        tensor: 2-D tensor of shape (m, n)
        rank: rank of approximation
        q_init: optional warm-start Q from previous round (for better approximation)

    Returns:
        P: (m, rank)
        Q: (n, rank)
    """
    if tensor.dim() != 2:
        # Fallback: cannot compress
        return tensor, None

    m, n = tensor.shape
    r = min(rank, m, n)

    # Initialize Q (warm-start if available)
    if q_init is not None and q_init.shape == (n, r):
        Q = q_init.clone()
    else:
        Q = torch.randn(n, r, device=tensor.device, dtype=tensor.dtype)

    # P = tensor @ Q
    P = tensor @ Q
    P = _orthogonalize(P)

    # Q = tensor^T @ P
    Q = tensor.t() @ P

    return P, Q


def powersgd_decompress(P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Reconstruct tensor from P, Q: tensor = P @ Q^T."""
    return P @ Q.t()


def powersgd_compress_state(
    lora_state: Dict[str, torch.Tensor],
    rank: int = 2,
    q_memory: Dict[str, torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Apply PowerSGD to every tensor in a LoRA state dict.

    Returns:
        compressed_state: dict with reconstructed (decompressed) tensors
        new_q_memory: updated Q for warm-start next round
    """
    compressed = {}
    new_q_memory = {}

    for key, tensor in lora_state.items():
        if tensor.dim() == 2:
            q_init = None if q_memory is None else q_memory.get(key, None)
            P, Q = powersgd_compress(tensor, rank=rank, q_init=q_init)
            reconstructed = powersgd_decompress(P, Q)
            compressed[key] = reconstructed
            new_q_memory[key] = Q.detach()
        else:
            # 1-D tensors: no compression
            compressed[key] = tensor
            new_q_memory[key] = None

    return compressed, new_q_memory


def powersgd_size_bytes(
    lora_state: Dict[str, torch.Tensor],
    rank: int = 2,
) -> int:
    """
    Compute communication cost for PowerSGD compressed update.
    Only (m + n) * r floats per 2-D tensor, full size for 1-D.
    """
    total = 0
    for tensor in lora_state.values():
        if tensor.dim() == 2:
            m, n = tensor.shape
            r = min(rank, m, n)
            total += (m + n) * r * 4  # float32
        else:
            total += tensor.numel() * 4
    return total
