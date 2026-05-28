"""
Baseline: LAG (Lazily Aggregated Gradient).

Reference: Chen et al., "LAG: Lazily Aggregated Gradient for Communication-Efficient
Distributed Learning", NeurIPS 2018.

Core idea: A client only sends its update to the central server if the update
differs sufficiently from the last-sent update. Otherwise, the server reuses the
stale update from that client (saving communication).

This is the CLOSEST baseline to CI-FL in concept:
- LAG: trigger = norm of (current - last_sent)
- CI-FL: trigger = cosine distance to nearest cache entry

Difference:
- LAG tracks per-client history (stale buffer)
- CI-FL uses a shared edge cache with eviction / EMA
- LAG operates on raw gradient norm; CI-FL on learned similarity structure

Trigger condition (LAG):
    || grad_k(t) - grad_k(t - tau_k) ||^2 >= threshold * || avg_last_D_diffs ||^2

Simplified form used here (LAG-WK variant):
    || new_update - last_sent ||^2 >= xi * || last_sent ||^2
"""

import torch
from typing import Dict, Optional


class LAGCompressor:
    """
    LAG compressor with per-client stale-buffer.

    Usage:
        comp = LAGCompressor(xi=0.1)
        send, bytes_sent = comp.should_send(client_id, lora_state)
        if send:
            ...transmit lora_state...
            comp.update_last_sent(client_id, lora_state)
    """

    def __init__(self, xi: float = 0.1):
        """
        Args:
            xi: trigger threshold. Higher = more skipping = less communication.
                xi=0 never skips (= FedAvg). xi=inf always skips (= Local).
        """
        self.xi = xi
        self.last_sent: Dict[str, Dict[str, torch.Tensor]] = {}

    def should_send(
        self,
        client_id: str,
        lora_state: Dict[str, torch.Tensor],
    ) -> bool:
        """
        Decide whether to transmit this client's update.

        Returns True if: (first time) OR (difference exceeds threshold).
        """
        if client_id not in self.last_sent:
            return True

        last = self.last_sent[client_id]

        # Compute ||new - last||^2 and ||last||^2
        diff_sq = 0.0
        last_sq = 0.0
        for key in lora_state:
            if key in last:
                diff = lora_state[key] - last[key]
                diff_sq += diff.pow(2).sum().item()
                last_sq += last[key].pow(2).sum().item()

        if last_sq < 1e-12:
            return True

        relative_change = diff_sq / last_sq
        return relative_change >= self.xi

    def update_last_sent(
        self,
        client_id: str,
        lora_state: Dict[str, torch.Tensor],
    ):
        """Cache the most recently transmitted state for this client."""
        self.last_sent[client_id] = {k: v.detach().clone() for k, v in lora_state.items()}

    def get_stale_state(self, client_id: str) -> Optional[Dict[str, torch.Tensor]]:
        """Return the stale (previously transmitted) state for a skipped client."""
        return self.last_sent.get(client_id, None)


def lag_size_bytes(lora_state: Dict[str, torch.Tensor]) -> int:
    """Full float32 size of a LoRA update (LAG transmits uncompressed when triggered)."""
    total = 0
    for tensor in lora_state.values():
        total += tensor.numel() * 4
    return total
