from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.numel()
    return correct / max(1, total)


@torch.no_grad()
def extract_features(encoder: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    encoder.eval()
    features = []
    labels = []
    for images, targets in loader:
        images = images.to(device)
        out = encoder(images)
        features.append(F.normalize(out, dim=1).cpu())
        labels.append(targets.cpu())
    return torch.cat(features, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def knn_monitor(
    encoder: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    k: int = 20,
) -> float:
    train_features, train_labels = extract_features(encoder, train_loader, device)
    test_features, test_labels = extract_features(encoder, test_loader, device)
    k = min(k, train_features.shape[0])
    correct = 0
    total = 0

    for features, labels in zip(test_features.split(256), test_labels.split(256)):
        similarity = features @ train_features.T
        indices = similarity.topk(k=k, dim=1).indices
        neighbor_labels = train_labels[indices]
        preds = torch.mode(neighbor_labels, dim=1).values
        correct += (preds == labels).sum().item()
        total += labels.numel()
    return correct / max(1, total)

