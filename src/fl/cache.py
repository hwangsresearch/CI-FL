"""
Phase 5: Cache mechanism - the core novelty of CI-FL.
Implements cache hit/miss, eviction policy, and write-back logic.
"""

import torch
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from src.fl.communication import LoRAUpdate, CacheResult


@dataclass
class CacheEntry:
    """A single cache entry storing a LoRA update pattern."""
    vector: torch.Tensor           # flattened LoRA delta
    lora_state: Dict[str, torch.Tensor]  # full LoRA state for aggregation
    client_id: str
    round_created: int
    round_last_accessed: int
    access_count: int = 1
    novelty_score: float = 0.0     # distance from nearest when inserted
    num_samples: int = 0


class CacheMemory:
    """
    Edge server cache memory for managing LoRA updates.

    Implements:
    - Cache hit/miss based on similarity threshold
    - EMA update on cache hit
    - Eviction policy (age + novelty)
    - Write-back tracking
    """

    def __init__(
        self,
        capacity: int = 20,
        similarity_threshold: float = 0.2,
        ema_alpha: float = 0.3,
        eviction_age_weight: float = 0.7,
        eviction_novelty_weight: float = 0.3,
        sync_interval: int = 5,
        novelty_threshold: float = 0.5,
        distance_metric: str = "cosine",
    ):
        self.capacity = capacity
        self.threshold = similarity_threshold
        self.ema_alpha = ema_alpha
        self.eviction_age_weight = eviction_age_weight
        self.eviction_novelty_weight = eviction_novelty_weight
        self.sync_interval = sync_interval
        self.novelty_threshold = novelty_threshold
        self.distance_metric = distance_metric

        self.entries: List[CacheEntry] = []
        self.current_round: int = 0

        # Write-back tracking
        self.miss_updates: List[LoRAUpdate] = []  # cache misses to forward
        self.rounds_since_sync: int = 0
        self.max_novelty_since_sync: float = 0.0

        # Statistics
        self.stats = {
            "total_hits": 0,
            "total_misses": 0,
            "total_evictions": 0,
            "hit_rate_history": [],
        }

    def _compute_distance(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """Compute distance between two flattened LoRA delta vectors."""
        if self.distance_metric == "cosine":
            sim = torch.nn.functional.cosine_similarity(
                a.unsqueeze(0), b.unsqueeze(0)
            ).item()
            return 1.0 - sim  # cosine distance
        elif self.distance_metric == "l2":
            return torch.norm(a - b, p=2).item()
        elif self.distance_metric == "l1":
            return torch.norm(a - b, p=1).item()
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")

    def process_update(self, update: LoRAUpdate) -> CacheResult:
        """
        Main cache logic: check if update is a hit or miss.

        Cache Hit (d < τ): update handled locally via EMA
        Cache Miss (d >= τ): update forwarded to central server
        """
        update_vec = update.delta_vector

        if not self.entries:
            # Empty cache -> always miss
            return self._handle_miss(update, float("inf"))

        # Compute distance to all cache entries
        distances = [
            self._compute_distance(update_vec, entry.vector)
            for entry in self.entries
        ]
        min_dist = min(distances)
        nearest_idx = distances.index(min_dist)

        if min_dist < self.threshold:
            return self._handle_hit(update, nearest_idx, min_dist)
        else:
            return self._handle_miss(update, min_dist)

    def _handle_hit(
        self, update: LoRAUpdate, entry_idx: int, distance: float
    ) -> CacheResult:
        """Cache hit: update existing entry via EMA."""
        entry = self.entries[entry_idx]
        alpha = self.ema_alpha

        # EMA update on the vector
        entry.vector = (1 - alpha) * entry.vector + alpha * update.delta_vector

        # EMA update on LoRA state
        for key in entry.lora_state:
            entry.lora_state[key] = (
                (1 - alpha) * entry.lora_state[key] + alpha * update.lora_state[key]
            )

        entry.round_last_accessed = self.current_round
        entry.access_count += 1
        entry.num_samples += update.num_samples

        self.stats["total_hits"] += 1

        return CacheResult(
            hit=True,
            forwarded=False,
            distance=distance,
            matched_entry_idx=entry_idx,
        )

    def _handle_miss(self, update: LoRAUpdate, distance: float) -> CacheResult:
        """Cache miss: insert new entry, possibly evict, and mark for forwarding."""
        # Evict if at capacity
        if len(self.entries) >= self.capacity:
            self._evict()

        new_entry = CacheEntry(
            vector=update.delta_vector.clone(),
            lora_state={k: v.clone() for k, v in update.lora_state.items()},
            client_id=update.client_id,
            round_created=self.current_round,
            round_last_accessed=self.current_round,
            novelty_score=distance if distance != float("inf") else 1.0,
            num_samples=update.num_samples,
        )
        self.entries.append(new_entry)

        # Track for write-back
        self.miss_updates.append(update)
        self.max_novelty_since_sync = max(self.max_novelty_since_sync, distance)

        self.stats["total_misses"] += 1

        return CacheResult(
            hit=False,
            forwarded=True,
            distance=distance,
        )

    def _evict(self):
        """
        Eviction policy: E(c) = α * Age(c) - β * Novelty(c)
        Higher score = evict first (old + low novelty).
        """
        scores = []
        for entry in self.entries:
            age = self.current_round - entry.round_created + 1
            normalized_age = age / max(self.current_round, 1)
            eviction_score = (
                self.eviction_age_weight * normalized_age
                - self.eviction_novelty_weight * entry.novelty_score
            )
            scores.append(eviction_score)

        victim_idx = scores.index(max(scores))
        self.entries.pop(victim_idx)
        self.stats["total_evictions"] += 1

    def should_writeback(self) -> bool:
        """Determine if edge should propagate cached updates to central."""
        conditions = [
            len(self.miss_updates) > 0,
            self.rounds_since_sync >= self.sync_interval,
            self.max_novelty_since_sync > self.novelty_threshold,
        ]
        return any(conditions)

    def get_writeback_updates(self) -> List[LoRAUpdate]:
        """Return updates to forward to central server and reset tracking."""
        updates = self.miss_updates.copy()
        self.miss_updates.clear()
        self.rounds_since_sync = 0
        self.max_novelty_since_sync = 0.0
        return updates

    def get_aggregated_state(self) -> Optional[Dict[str, torch.Tensor]]:
        """
        Aggregate all cache entries into a single LoRA state.
        Used for local edge aggregation.
        """
        if not self.entries:
            return None

        total_samples = sum(e.num_samples for e in self.entries)
        if total_samples == 0:
            total_samples = len(self.entries)
            weights = [1.0 / total_samples] * len(self.entries)
        else:
            weights = [e.num_samples / total_samples for e in self.entries]

        keys = self.entries[0].lora_state.keys()
        aggregated = {}
        for key in keys:
            aggregated[key] = sum(
                w * e.lora_state[key].float()
                for w, e in zip(weights, self.entries)
            )

        return aggregated

    def advance_round(self):
        """Call at the end of each FL round."""
        total = self.stats["total_hits"] + self.stats["total_misses"]
        if total > 0:
            hit_rate = self.stats["total_hits"] / total
            self.stats["hit_rate_history"].append(hit_rate)

        self.current_round += 1
        self.rounds_since_sync += 1

    def get_stats(self) -> Dict:
        """Return cache statistics for logging."""
        total = self.stats["total_hits"] + self.stats["total_misses"]
        return {
            "cache_size": len(self.entries),
            "capacity": self.capacity,
            "total_hits": self.stats["total_hits"],
            "total_misses": self.stats["total_misses"],
            "total_evictions": self.stats["total_evictions"],
            "hit_rate": self.stats["total_hits"] / max(total, 1),
            "occupancy": len(self.entries) / self.capacity,
        }
