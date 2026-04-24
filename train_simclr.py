from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import optim
from tqdm import tqdm

from src.checkpoint import save_checkpoint
from src.data import DataConfig, cifar10_eval_loaders, cifar10_ssl_loader
from src.eval import knn_monitor
from src.losses import nt_xent_loss
from src.models import SimCLR
from src.utils import AverageMeter, append_csv, ensure_dir, get_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SimCLR on CIFAR-10.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument("--knn-every", type=int, default=5)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--results-dir", default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    ensure_dir(args.checkpoint_dir)
    ensure_dir(args.results_dir)

    data_config = DataConfig(args.data_dir, args.batch_size, args.num_workers, args.subset)
    ssl_loader = cifar10_ssl_loader(data_config)
    train_eval_loader, test_loader = cifar10_eval_loaders(data_config)

    model = SimCLR().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_log = Path(args.results_dir) / "simclr_loss.csv"
    knn_log = Path(args.results_dir) / "simclr_knn.csv"

    for epoch in range(1, args.epochs + 1):
        model.train()
        meter = AverageMeter()
        progress = tqdm(ssl_loader, desc=f"SimCLR epoch {epoch}/{args.epochs}")
        for (view1, view2), _ in progress:
            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)
            z1 = model(view1)
            z2 = model(view2)
            loss = nt_xent_loss(z1, z2, temperature=args.temperature)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            meter.update(loss.item(), view1.size(0))
            progress.set_postfix(loss=f"{meter.avg:.4f}")

        append_csv(loss_log, {"epoch": epoch, "loss": meter.avg}, ["epoch", "loss"])

        if epoch % args.knn_every == 0 or epoch == args.epochs:
            acc = knn_monitor(model.encoder, train_eval_loader, test_loader, device, k=args.knn_k)
            append_csv(knn_log, {"epoch": epoch, "knn_accuracy": acc}, ["epoch", "knn_accuracy"])
            print(f"kNN monitor accuracy: {acc:.4f}")

        save_checkpoint(
            Path(args.checkpoint_dir) / "simclr_latest.pt",
            model,
            epoch,
            {"optimizer_state": optimizer.state_dict(), "args": vars(args)},
        )

    save_checkpoint(Path(args.checkpoint_dir) / "simclr_final.pt", model, args.epochs, {"args": vars(args)})


if __name__ == "__main__":
    main()

