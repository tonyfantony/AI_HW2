from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .utils import ensure_dir


def save_checkpoint(path: str | Path, model: nn.Module, epoch: int, extra: dict | None = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_model_state(path: str | Path, model: nn.Module, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    return checkpoint

