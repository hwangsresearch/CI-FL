"""
Communication cost tracking and comparison.
"""

from typing import Dict, List
from dataclasses import dataclass, field


@dataclass
class CommunicationTracker:
    """Track communication costs across FL rounds."""

    client_to_edge_bytes: int = 0
    edge_to_central_bytes: int = 0
    central_to_edge_bytes: int = 0
    edge_to_client_bytes: int = 0

    round_history: List[Dict] = field(default_factory=list)

    def log_client_to_edge(self, nbytes: int):
        self.client_to_edge_bytes += nbytes

    def log_edge_to_central(self, nbytes: int):
        self.edge_to_central_bytes += nbytes

    def log_central_to_edge(self, nbytes: int):
        self.central_to_edge_bytes += nbytes

    def log_edge_to_client(self, nbytes: int):
        self.edge_to_client_bytes += nbytes

    def end_round(self):
        self.round_history.append({
            "client_to_edge": self.client_to_edge_bytes,
            "edge_to_central": self.edge_to_central_bytes,
            "total_uplink": self.client_to_edge_bytes + self.edge_to_central_bytes,
            "total_downlink": self.central_to_edge_bytes + self.edge_to_client_bytes,
        })

    @property
    def total_bytes(self) -> int:
        return (
            self.client_to_edge_bytes
            + self.edge_to_central_bytes
            + self.central_to_edge_bytes
            + self.edge_to_client_bytes
        )

    @property
    def total_mb(self) -> float:
        return self.total_bytes / (1024 * 1024)

    def summary(self) -> Dict:
        return {
            "client_to_edge_MB": self.client_to_edge_bytes / (1024 * 1024),
            "edge_to_central_MB": self.edge_to_central_bytes / (1024 * 1024),
            "total_uplink_MB": (self.client_to_edge_bytes + self.edge_to_central_bytes) / (1024 * 1024),
            "total_MB": self.total_mb,
            "num_rounds": len(self.round_history),
        }


def compare_communication(
    methods: Dict[str, CommunicationTracker],
) -> Dict[str, Dict]:
    """Compare communication costs across methods."""
    comparison = {}
    for name, tracker in methods.items():
        comparison[name] = tracker.summary()

    # Compute relative savings vs FedAvg
    if "FedAvg" in comparison:
        baseline = comparison["FedAvg"]["total_MB"]
        for name in comparison:
            if baseline > 0:
                comparison[name]["savings_vs_fedavg"] = (
                    1 - comparison[name]["total_MB"] / baseline
                )

    return comparison
