"""
Phase 4.2: FL Client - local training with LoRA.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional
import copy

from src.models.lora_wrapper import LoRAModel
from src.fl.communication import LoRAUpdate


class FLClient:
    def __init__(
        self,
        client_id: str,
        model: LoRAModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr: float = 0.001,
        local_epochs: int = 3,
        device: str = "cuda",
    ):
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.lr = lr
        self.local_epochs = local_epochs
        self.device = device

        self.criterion = nn.BCEWithLogitsLoss()

    def train(self, round_num: int) -> LoRAUpdate:
        """
        Perform local training and return LoRA update.
        """
        self.model.to(self.device)
        self.model.train()

        # Save initial LoRA state (before training)
        initial_state = copy.deepcopy(self.model.get_lora_state_dict())

        # Only optimize LoRA parameters
        optimizer = torch.optim.AdamW(
            self.model.lora_parameters(), lr=self.lr
        )

        total_loss = 0.0
        total_samples = 0

        for epoch in range(self.local_epochs):
            for x, y in self.train_loader:
                x = x.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(x).squeeze(-1)
                loss = self.criterion(logits, y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                total_samples += x.size(0)

        avg_loss = total_loss / max(total_samples, 1)

        # Compute delta: current - initial
        current_state = self.model.get_lora_state_dict()
        delta_state = {
            key: current_state[key] - initial_state[key]
            for key in current_state
        }

        # Flatten delta for cache
        delta_vector = torch.cat([d.flatten() for d in delta_state.values()])

        # Evaluate if val_loader exists
        val_metrics = {}
        if self.val_loader is not None:
            val_metrics = self.evaluate()

        update = LoRAUpdate(
            client_id=self.client_id,
            round_num=round_num,
            lora_state=current_state,
            delta_vector=delta_vector,
            num_samples=total_samples,
            metadata={
                "train_loss": avg_loss,
                **val_metrics,
            },
        )

        return update

    def evaluate(self) -> Dict:
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for x, y in self.val_loader:
                x = x.to(self.device)
                y = y.to(self.device)

                logits = self.model(x).squeeze(-1)
                loss = self.criterion(logits, y)
                probs = torch.sigmoid(logits)

                total_loss += loss.item() * x.size(0)
                correct += ((probs > 0.5).float() == y).sum().item()
                total += x.size(0)
                all_probs.extend(probs.cpu().tolist())
                all_labels.extend(y.cpu().tolist())

        return {
            "val_loss": total_loss / max(total, 1),
            "val_accuracy": correct / max(total, 1),
        }

    def apply_update(self, lora_state: Dict[str, torch.Tensor]):
        """Receive aggregated LoRA state from edge/central server."""
        self.model.set_lora_state_dict(lora_state)
