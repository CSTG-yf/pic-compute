from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelSpec:
    name: str = "convnext_tiny"
    num_classes: int = 17
    pretrained: bool = True
    parameter_limit: int = 38_000_000


def create_model(spec: ModelSpec) -> nn.Module:
    try:
        import timm
    except ImportError as exc:
        raise ImportError("timm is required. Install project dependencies before training.") from exc

    model = timm.create_model(
        spec.name,
        pretrained=spec.pretrained,
        num_classes=spec.num_classes,
    )
    params = count_parameters(model)
    if params > spec.parameter_limit:
        raise ValueError(
            f"Model {spec.name} has {params:,} parameters, exceeding "
            f"the {spec.parameter_limit:,} competition limit."
        )
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def load_checkpoint_model(checkpoint_path: str, device: torch.device) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    spec = ModelSpec(
        name=checkpoint["model_name"],
        num_classes=len(checkpoint["class_names"]),
        pretrained=False,
        parameter_limit=checkpoint.get("parameter_limit", 38_000_000),
    )
    model = create_model(spec)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint

