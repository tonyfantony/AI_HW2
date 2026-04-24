from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn, optim
from tqdm import tqdm

from src.checkpoint import load_model_state, save_checkpoint
from src.data import DataConfig, cifar10_eval_loaders
from src.eval import accuracy
from src.models import LinearProbe, SimCLR, make_cifar_resnet18
from src.utils import AverageMeter, append_csv, ensure_dir, get_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Linear probe a frozen encoder.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint", default="checkpoints/simclr_final.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--results-dir", default="results")
    return parser.parse_args()


def load_encoder(checkpoint_path: str, device: torch.device) -> nn.Module:
    if Path(checkpoint_path).exists():
        simclr = SimCLR().to(device)
        load_model_state(checkpoint_path, simclr, device)
        return simclr.encoder
    print(f"Warning: {checkpoint_path} not found. Using a random frozen encoder for smoke testing.")
    return make_cifar_resnet18().to(device)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    ensure_dir(args.checkpoint_dir)
    ensure_dir(args.results_dir)

    data_config = DataConfig(args.data_dir, args.batch_size, args.num_workers, args.subset)
    train_loader, test_loader = cifar10_eval_loaders(data_config, train_shuffle=True)
    encoder = load_encoder(args.checkpoint, device)
    model = LinearProbe(encoder).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    log_path = Path(args.results_dir) / "linear_probe.csv"

    for epoch in range(1, args.epochs + 1):
        model.train()
        meter = AverageMeter()
        progress = tqdm(train_loader, desc=f"Linear probe epoch {epoch}/{args.epochs}")
        for images, targets in progress:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            meter.update(loss.item(), images.size(0))
            progress.set_postfix(loss=f"{meter.avg:.4f}")

        test_acc = accuracy(model, test_loader, device)
        append_csv(log_path, {"epoch": epoch, "loss": meter.avg, "test_accuracy": test_acc}, ["epoch", "loss", "test_accuracy"])
        print(f"Linear probe test accuracy: {test_acc:.4f}")

    save_checkpoint(Path(args.checkpoint_dir) / "linear_probe_final.pt", model, args.epochs, {"args": vars(args)})


if __name__ == "__main__":
    main()

