from __future__ import annotations

from dataclasses import dataclass

from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class TwoCropTransform:
    """Return two independent augmented views of one image."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return self.transform(x), self.transform(x)


@dataclass(frozen=True)
class DataConfig:
    data_dir: str = "data"
    batch_size: int = 64
    num_workers: int = 2
    subset: int | None = None
    pin_memory: bool = False


def simclr_transform():
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.4,
                        contrast=0.4,
                        saturation=0.4,
                        hue=0.1,
                    )
                ],
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def eval_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def _maybe_subset(dataset: Dataset, subset: int | None) -> Dataset:
    if subset is None:
        return dataset
    return Subset(dataset, range(min(subset, len(dataset))))


def cifar10_ssl_loader(config: DataConfig) -> DataLoader:
    dataset = datasets.CIFAR10(
        root=config.data_dir,
        train=True,
        download=True,
        transform=TwoCropTransform(simclr_transform()),
    )
    dataset = _maybe_subset(dataset, config.subset)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True,
    )


def cifar10_eval_loaders(config: DataConfig, train_shuffle: bool = False) -> tuple[DataLoader, DataLoader]:
    train_set = datasets.CIFAR10(
        root=config.data_dir,
        train=True,
        download=True,
        transform=eval_transform(),
    )
    test_set = datasets.CIFAR10(
        root=config.data_dir,
        train=False,
        download=True,
        transform=eval_transform(),
    )
    train_set = _maybe_subset(train_set, config.subset)
    test_subset = None if config.subset is None else max(1, config.subset // 5)
    test_set = _maybe_subset(test_set, test_subset)
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=train_shuffle,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    return train_loader, test_loader
