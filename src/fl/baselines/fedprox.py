"""
Baseline: FedProx - FedAvg with proximal term for heterogeneity robustness.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional
from tqdm import tqdm
import copy

from src.models.lora_wrapper import LoRAModel
from src.fl.communication import aggregate_lora_states, LoRAUpdate
from src.utils.logging import MetricsLogger


class FedProxClient:
    """Client with proximal term: mu/2 * ||w - w_global||^2."""

    def __init__(
        self,
        client_id: str,
        model: LoRAModel,
        train_loader,
        val_loader=None,
        lr: float = 0.001,
        local_epochs: int = 3,
        mu: float = 0.01,
        device: str = "cuda",
    ):
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.lr = lr
        self.local_epochs = local_epochs
        self.mu = mu
        self.device = device
        self.criterion = nn.BCEWithLogitsLoss()

    def train(self, round_num: int, global_state: Optional[Dict] = None) -> LoRAUpdate:
        self.model.to(self.device)
        self.model.train()

        initial_state = copy.deepcopy(self.model.get_lora_state_dict())
        optimizer = torch.optim.AdamW(self.model.lora_parameters(), lr=self.lr)

        total_loss = 0.0
        total_samples = 0

        for epoch in range(self.local_epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(x).squeeze(-1)
                loss = self.criterion(logits, y)

                # Proximal term
                if global_state is not None:
                    prox_loss = 0.0
                    current = self.model.get_lora_state_dict()
                    for key in current:
                        if key in global_state:
                            prox_loss += torch.norm(
                                current[key] - global_state[key].to(self.device)
                            ) ** 2
                    loss += (self.mu / 2) * prox_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                total_samples += x.size(0)

        current_state = self.model.get_lora_state_dict()
        delta_vector = torch.cat([
            (current_state[k] - initial_state[k]).flatten()
            for k in current_state
        ])

        return LoRAUpdate(
            client_id=self.client_id,
            round_num=round_num,
            lora_state=current_state,
            delta_vector=delta_vector,
            num_samples=total_samples,
            metadata={"train_loss": total_loss / max(total_samples, 1)},
        )

    def apply_update(self, lora_state: Dict[str, torch.Tensor]):
        self.model.set_lora_state_dict(lora_state)


class FedProxOrchestrator:
    def __init__(
        self,
        clients: Dict[str, FedProxClient],
        num_rounds: int = 100,
        logger: Optional[MetricsLogger] = None,
    ):
        self.clients = clients
        self.num_rounds = num_rounds
        self.logger = logger
        self.global_state: Optional[Dict[str, torch.Tensor]] = None
        self.communication_bytes: int = 0

    def run(self) -> Dict:
        history = {"round_metrics": []}

        for round_num in tqdm(range(self.num_rounds), desc="FedProx"):
            if self.global_state is not None:
                for client in self.clients.values():
                    client.apply_update(self.global_state)

            updates = []
            round_metrics = {"clients": {}}
            for cid, client in self.clients.items():
                update = client.train(round_num, self.global_state)
                updates.append(update)
                self.communication_bytes += update.size_bytes()
                round_metrics["clients"][cid] = update.metadata

            self.global_state = aggregate_lora_states(updates)
            history["round_metrics"].append(round_metrics)

        return history
