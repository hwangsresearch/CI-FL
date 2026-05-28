"""
Evaluation metrics for clinical prediction tasks.
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    confusion_matrix,
)
from typing import Dict, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute all evaluation metrics."""
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }

    # AUROC requires both classes present
    if len(np.unique(y_true)) > 1:
        metrics["auroc"] = roc_auc_score(y_true, y_prob)
        metrics["auprc"] = average_precision_score(y_true, y_prob)
    else:
        metrics["auroc"] = 0.0
        metrics["auprc"] = 0.0

    return metrics


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
) -> Dict[str, float]:
    """Evaluate model on a dataloader."""
    model.eval()
    model.to(device)

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            logits = model(x).squeeze(-1)
            probs = torch.sigmoid(logits)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(y.numpy())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)

    return compute_metrics(y_true, y_prob)


def evaluate_all_clients(
    model: nn.Module,
    client_test_loaders: Dict[str, DataLoader],
    device: str = "cuda",
) -> Dict[str, Dict[str, float]]:
    """Evaluate model on all clients' test data."""
    results = {}
    all_probs = []
    all_labels = []

    for client_id, loader in client_test_loaders.items():
        client_metrics = evaluate_model(model, loader, device)
        results[client_id] = client_metrics

        # Collect for global metrics
        model.eval()
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                logits = model(x).squeeze(-1)
                probs = torch.sigmoid(logits)
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(y.numpy())

    # Global metrics
    if all_labels:
        results["global"] = compute_metrics(
            np.array(all_labels), np.array(all_probs)
        )

    return results
