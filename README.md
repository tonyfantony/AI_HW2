# AI HW2 SimCLR on CIFAR-10

This project implements the required experiments for AI HW2:

- SimCLR self-supervised learning on CIFAR-10 with a CIFAR-friendly ResNet-18 backbone.
- kNN monitor during SSL training.
- Linear probing with the frozen SSL encoder.
- Supervised learning from scratch using the same backbone.
- Report-ready CSV logs and plots.

All models are trained from scratch. No pretrained weights are used.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts automatically download CIFAR-10 into `data/`.

## Smoke Test

These commands use small subsets so you can verify the code path quickly:

```bash
python train_simclr.py --epochs 1 --batch-size 16 --subset 256 --knn-every 1
python linear_probe.py --epochs 1 --batch-size 16 --subset 256
python train_supervised.py --epochs 1 --batch-size 16 --subset 256
python plot_results.py
```

## Required Experiments

Baseline SimCLR training:

```bash
python train_simclr.py --epochs 200 --batch-size 64
```

Linear probing on the trained SSL backbone:

```bash
python linear_probe.py --epochs 100 --batch-size 64
```

Supervised baseline from scratch:

```bash
python train_supervised.py --epochs 100 --batch-size 64
```

Generate plots:

```bash
python plot_results.py
```

Run the full required sequence in one command:

```bash
./run_full_training.sh
```

This runs SimCLR for 200 epochs, linear probing for 100 epochs, supervised training for 100 epochs, then generates plots.

For a long local run with logs:

```bash
./run_full_training_logged.sh
tail -f logs/full_training.log
```

## Outputs

- Checkpoints: `checkpoints/`
- CSV logs and metric summaries: `results/`
- Plots: `results/plots/`
- Report template: `report/report_template.md`

## Useful Options

- `--device auto|cuda|mps|cpu`
- `--batch-size 64`
- `--subset 256` for quick tests
- `--temperature 0.5`
- `--knn-k 20`
- `--knn-every 5`
- `--checkpoint path/to/file.pt`
- `--num-workers 0` is the default for local macOS stability.
