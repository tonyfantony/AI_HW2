from __future__ import annotations

import torch
import torch.nn.functional as F


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """Compute SimCLR NT-Xent loss for two augmented batches of size N."""

    if z1.shape != z2.shape:
        raise ValueError(f"Expected matching view shapes, got {z1.shape} and {z2.shape}")
    batch_size = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    z = F.normalize(z, dim=1)
    logits = torch.matmul(z, z.T) / temperature
    logits.fill_diagonal_(float("-inf"))
    labels = torch.arange(2 * batch_size, device=z.device)
    labels = (labels + batch_size) % (2 * batch_size)
    return F.cross_entropy(logits, labels)

