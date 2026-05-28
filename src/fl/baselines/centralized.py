"""
Baseline: Centralized training - upper bound (all data pooled).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional
from tqdm import tqdm


class CentralizedTrainer:
    """Non-federated training with all data pooled."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr: float = 0.001,
        num_epochs: int = 50,
        device: str = "cuda",
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.lr = lr
        self.num_epochs = num_epochs
        self.device = device
        self.criterion = nn.BCEWithLogitsLoss()

    def run(self) -> Dict:
        self.model.to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)

        history = {"train_loss": [], "val_loss": [], "val_accuracy": []}

        for epoch in tqdm(range(self.num_epochs), desc="Centralized"):
            self.model.train()
            total_loss = 0.0
            total_samples = 0

            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(x).squeeze(-1)
                loss = self.criterion(logits, y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                total_samples += x.size(0)

            history["train_loss"].append(total_loss / max(total_samples, 1))

            if self.val_loader:
                val_metrics = self._evaluate()
                history["val_loss"].append(val_metrics["val_loss"])
                history["val_accuracy"].append(val_metrics["val_accuracy"])

        return history

    def _evaluate(self) -> Dict:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for x, y in self.val_loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x).squeeze(-1)
                loss = self.criterion(logits, y)
                probs = torch.sigmoid(logits)

                total_loss += loss.item() * x.size(0)
                correct += ((probs > 0.5).float() == y).sum().item()
                total += x.size(0)

        return {
            "val_loss": total_loss / max(total, 1),
            "val_accuracy": correct / max(total, 1),
        }
