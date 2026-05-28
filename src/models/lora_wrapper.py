"""
Phase 3.2: LoRA (Low-Rank Adaptation) wrapper for ClinicalTransformer.
Custom implementation for fine-grained control over delta extraction.
"""

import torch
import torch.nn as nn
import copy
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class LoRAConfig:
    r: int = 4
    alpha: int = 16
    dropout: float = 0.05
    target_modules: List[str] = None

    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = ["q_proj", "v_proj"]
        self.scaling = self.alpha / self.r


class LoRALinear(nn.Module):
    """
    LoRA-augmented linear layer.
    output = W @ x + (B @ A) @ x * scaling
    """

    def __init__(
        self,
        original: nn.Linear,
        r: int = 4,
        scaling: float = 4.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.original = original
        self.original.weight.requires_grad_(False)
        if self.original.bias is not None:
            self.original.bias.requires_grad_(False)

        in_features = original.in_features
        out_features = original.out_features

        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.scaling = scaling
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.original(x)
        lora_out = (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out

    def get_delta(self) -> torch.Tensor:
        """Compute ΔW = B @ A * scaling."""
        return (self.lora_B @ self.lora_A * self.scaling).detach()

    def get_lora_params(self) -> Dict[str, torch.Tensor]:
        return {
            "lora_A": self.lora_A.detach().clone(),
            "lora_B": self.lora_B.detach().clone(),
        }


class LoRAModel(nn.Module):
    """
    Wraps a ClinicalTransformer with LoRA layers on target modules.
    """

    def __init__(self, base_model: nn.Module, config: LoRAConfig):
        super().__init__()
        self.base_model = base_model
        self.config = config
        self.lora_layers: Dict[str, LoRALinear] = {}

        self._inject_lora()

    def _inject_lora(self):
        """Replace target linear layers with LoRA-augmented versions."""
        for name, module in self.base_model.named_modules():
            for target in self.config.target_modules:
                if name.endswith(target):
                    # Get parent module
                    parts = name.split(".")
                    parent = self.base_model
                    for p in parts[:-1]:
                        parent = getattr(parent, p)

                    original = getattr(parent, parts[-1])
                    lora_layer = LoRALinear(
                        original,
                        r=self.config.r,
                        scaling=self.config.scaling,
                        dropout=self.config.dropout,
                    )
                    setattr(parent, parts[-1], lora_layer)
                    self.lora_layers[name] = lora_layer

        print(f"Injected LoRA into {len(self.lora_layers)} layers: "
              f"{list(self.lora_layers.keys())}")

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.base_model(x, **kwargs)

    def get_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        """Get all LoRA parameters."""
        state = {}
        for name, layer in self.lora_layers.items():
            params = layer.get_lora_params()
            state[f"{name}.lora_A"] = params["lora_A"]
            state[f"{name}.lora_B"] = params["lora_B"]
        return state

    def set_lora_state_dict(self, state: Dict[str, torch.Tensor]):
        """Load LoRA parameters."""
        for name, layer in self.lora_layers.items():
            layer.lora_A.data.copy_(state[f"{name}.lora_A"])
            layer.lora_B.data.copy_(state[f"{name}.lora_B"])

    def get_all_deltas(self) -> Dict[str, torch.Tensor]:
        """Get ΔW for all LoRA layers."""
        return {name: layer.get_delta() for name, layer in self.lora_layers.items()}

    def get_flattened_delta(self) -> torch.Tensor:
        """Flatten all LoRA deltas into a single vector (for cache similarity)."""
        deltas = self.get_all_deltas()
        return torch.cat([d.flatten() for d in deltas.values()])

    def lora_parameters(self):
        """Return only LoRA trainable parameters."""
        params = []
        for layer in self.lora_layers.values():
            params.extend([layer.lora_A, layer.lora_B])
        return params

    def num_lora_params(self) -> int:
        return sum(p.numel() for p in self.lora_parameters())

    def num_total_params(self) -> int:
        return sum(p.numel() for p in self.base_model.parameters())
