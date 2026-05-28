"""
Cache statistics collection and visualization helpers.
"""

from typing import Dict, List
import json
from pathlib import Path


class CacheStatsCollector:
    """Collect and analyze cache statistics across rounds."""

    def __init__(self):
        self.round_stats: List[Dict] = []

    def log_round(self, round_num: int, edge_stats: Dict[str, Dict]):
        entry = {"round": round_num}
        total_hits = 0
        total_misses = 0

        for edge_name, stats in edge_stats.items():
            entry[f"{edge_name}_hits"] = stats.get("round_hits", 0)
            entry[f"{edge_name}_misses"] = stats.get("round_misses", 0)
            entry[f"{edge_name}_occupancy"] = stats.get("occupancy", 0)
            entry[f"{edge_name}_evictions"] = stats.get("total_evictions", 0)
            total_hits += stats.get("round_hits", 0)
            total_misses += stats.get("round_misses", 0)

        total = total_hits + total_misses
        entry["global_hit_rate"] = total_hits / max(total, 1)
        entry["global_hits"] = total_hits
        entry["global_misses"] = total_misses

        self.round_stats.append(entry)

    def get_summary(self) -> Dict:
        if not self.round_stats:
            return {}

        hit_rates = [s["global_hit_rate"] for s in self.round_stats]
        return {
            "avg_hit_rate": sum(hit_rates) / len(hit_rates),
            "final_hit_rate": hit_rates[-1] if hit_rates else 0,
            "max_hit_rate": max(hit_rates) if hit_rates else 0,
            "total_rounds": len(self.round_stats),
        }

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({
                "round_stats": self.round_stats,
                "summary": self.get_summary(),
            }, f, indent=2)
