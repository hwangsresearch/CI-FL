"""
Baseline: DGC (Deep Gradient Compression).

Reference: Lin et al., "Deep Gradient Compression: Reducing the Communication
Bandwidth for Distributed Training", ICLR 2018.

Key ingredients:
1. Sparsification: Keep top-k% gradients by magnitude
2. Error feedback (residual accumulation): Unselected gradients are accumulated
   locally and added to the next round's gradient
3. Momentum correction: Apply momentum to the accumulated residuals
4. Gradient clipping (optional, skipped here for simplicity)

Unlike plain Top-K, DGC does NOT lose the small gradients — they accumulate
in a local residual buffer and eventually become large enough to be sent.

This is the stronger version of Top-K and addresses the error-feedback
weakness of naive sparsification.
"""

import torch
from typing import Dict


class DGCCompressor:
    """
    DGC compressor with per-tensor residual memory.

    Usage:
        compressor = DGCCompressor(sparsity=0.99, momentum=0.9)
        compressed_state, comm_bytes = compressor.compress(lora_state)
    """

    def __init__(self, sparsity: float = 0.99, momentum: float = 0.9):
        """
        Args:
            sparsity: fraction of gradients to ZERO OUT (e.g. 0.99 = keep top 1%)
            momentum: momentum factor for error feedback correction
        """
        self.sparsity = sparsity
        self.momentum = momentum
        self.residuals: Dict[str, torch.Tensor] = {}
        self.velocities: Dict[str, torch.Tensor] = {}

    def compress(
        self,
        lora_state: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compress lora_state using DGC.
        Accumulates unselected gradients in residual buffer.
        """
        compressed = {}

        for key, grad in lora_state.items():
            # Initialize residual / velocity buffers
            if key not in self.residuals:
                self.residuals[key] = torch.zeros_like(grad)
                self.velocities[key] = torch.zeros_like(grad)

            # Momentum correction:
            #   v_t = momentum * v_{t-1} + grad
            #   residual += v_t
            self.velocities[key].mul_(self.momentum).add_(grad)
            accumulated = self.residuals[key] + self.velocities[key]

            # Top-k sparsification by magnitude
            flat = accumulated.flatten()
            k = max(1, int(flat.numel() * (1 - self.sparsity)))
            _, indices = torch.topk(flat.abs(), k)

            mask = torch.zeros_like(flat)
            mask[indices] = 1.0
            mask = mask.reshape(accumulated.shape)

            # Selected values go to the wire
            selected = accumulated * mask
            compressed[key] = selected

            # Unselected values remain in residual buffer
            self.residuals[key] = accumulated * (1 - mask)

            # Reset velocity for the SELECTED positions (they are no longer "in flight")
            self.velocities[key] = self.velocities[key] * (1 - mask)

        return compressed

    def size_bytes(
        self,
        lora_state: Dict[str, torch.Tensor],
    ) -> int:
        """
        Compute communication cost.
        Only non-zero values + indices need to be transmitted.
        """
        total = 0
        for tensor in lora_state.values():
            k = max(1, int(tensor.numel() * (1 - self.sparsity)))
            # 4 bytes (value) + 4 bytes (index) per non-zero
            total += k * 8
        return total
