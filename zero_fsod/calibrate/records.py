"""In-memory detection record dicts (CPU tensors)."""
from typing import Dict

import torch


def prediction_dict(boxes: torch.Tensor, labels: torch.Tensor, scores: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {"boxes": boxes.cpu(), "labels": labels.cpu(), "scores": scores.cpu()}


def target_dict(boxes: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {"boxes": boxes.cpu(), "labels": labels.cpu()}
