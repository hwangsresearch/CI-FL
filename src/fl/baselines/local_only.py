"""
Baseline: Local Only - each client trains independently (no federation).
Lower bound on collaborative benefit.
"""

from typing import Dict, Optional
from tqdm import tqdm

from src.fl.client import FLClient
from src.utils.logging import MetricsLogger


class LocalOnlyOrchestrator:
    """Each client trains locally with no communication."""

    def __init__(
        self,
        clients: Dict[str, FLClient],
        num_rounds: int = 100,
        logger: Optional[MetricsLogger] = None,
    ):
        self.clients = clients
        self.num_rounds = num_rounds
        self.logger = logger

    def run(self) -> Dict:
        history = {"round_metrics": []}

        for round_num in tqdm(range(self.num_rounds), desc="Local Only"):
            round_metrics = {"clients": {}}
            for cid, client in self.clients.items():
                update = client.train(round_num)
                round_metrics["clients"][cid] = update.metadata

            round_metrics["forwarded_to_central"] = 0
            history["round_metrics"].append(round_metrics)

        return history
