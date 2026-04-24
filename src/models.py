from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18


def make_cifar_resnet18() -> nn.Module:
    backbone = resnet18(weights=None)
    backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    backbone.maxpool = nn.Identity()
    backbone.fc = nn.Identity()
    return backbone


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 512, hidden_dim: int = 512, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimCLR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = make_cifar_resnet18()
        self.projector = ProjectionHead()

    def forward(self, x: torch.Tensor, return_representation: bool = False) -> torch.Tensor:
        representation = self.encoder(x)
        if return_representation:
            return representation
        return self.projector(representation)


class SupervisedResNet18(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.encoder = make_cifar_resnet18()
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))


class LinearProbe(nn.Module):
    def __init__(self, encoder: nn.Module, num_classes: int = 10) -> None:
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(512, num_classes)
        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.encoder(x)
        return self.classifier(features)

