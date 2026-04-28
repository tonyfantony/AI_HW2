#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p logs
exec >> logs/full_training.log 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting full AI HW2 training"
./run_full_training.sh
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Full AI HW2 training completed"
