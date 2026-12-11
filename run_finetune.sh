#!/usr/bin/env bash
# =============================================================================
# run_finetune.sh -- Stage 1 only: VB-CGCD-aligned base-session fine-tuning and
# feature extraction, for one or more datasets.
#
# This script does NOT run the continual C-GCD stage. It reports the closed-set
# top-1 accuracy on the TEST split restricted to the base classes, which is the
# metric VB-CGCD prints per epoch and the only supervised metric defined here
# (the classification head is trained on the base classes alone).
#
# Usage:
#   bash run_finetune.sh                              # all four datasets
#   DATASETS="cub200" bash run_finetune.sh            # one dataset
#   FORCE=1 bash run_finetune.sh                      # re-extract existing blobs
#   EPOCHS=20 DATASETS="cub200" bash run_finetune.sh
#
# Per-dataset source overrides:
#   CUB200_SOURCE=parquet PARQUET_DIR=./data/cub200 bash run_finetune.sh
#   CUB200_SOURCE=cub_root CUB_ROOT=/data/CUB_200_2011 bash run_finetune.sh
#   CIFAR100_SOURCE=imagefolder TRAIN_DIR=... TEST_DIR=... bash run_finetune.sh
# =============================================================================
set -uo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

DATASETS=${DATASETS:-"cifar100 imagenet100 tinyimagenet cub200"}
MODEL=${MODEL:-dino_vitb16}
OUTDIR=${OUTDIR:-./features}
LOGDIR=${LOGDIR:-logs/finetune}
SUFFIX=${SUFFIX:-perf_aligned}

EPOCHS=${EPOCHS:-10}
LR=${LR:-1e-3}
BS=${BS:-128}
WORKERS=${WORKERS:-4}
DEVICE=${DEVICE:-cuda:1}

# Data source per dataset. "hf" pulls from the Hub; cub200 defaults to local
# parquet shards because the upstream repo is often unreachable.
CIFAR100_SOURCE=${CIFAR100_SOURCE:-hf}
IMAGENET100_SOURCE=${IMAGENET100_SOURCE:-hf}
TINYIMAGENET_SOURCE=${TINYIMAGENET_SOURCE:-hf}
CUB200_SOURCE=${CUB200_SOURCE:-parquet}

PARQUET_DIR=${PARQUET_DIR:-./data/cub200}
CUB_ROOT=${CUB_ROOT:-/data/CUB_200_2011}
TRAIN_DIR=${TRAIN_DIR:-}
TEST_DIR=${TEST_DIR:-}

mkdir -p "$LOGDIR" "$OUTDIR"

source_for() {
  case "$1" in
    cifar100)     echo "$CIFAR100_SOURCE" ;;
    imagenet100)  echo "$IMAGENET100_SOURCE" ;;
    tinyimagenet) echo "$TINYIMAGENET_SOURCE" ;;
    cub200)       echo "$CUB200_SOURCE" ;;
  esac
}

for ds in $DATASETS; do
  src=$(source_for "$ds")
  blob="$OUTDIR/${ds}_${MODEL}_${SUFFIX}.pt"
  log="$LOGDIR/${ds}.log"

  if [[ -s "$blob" && "${FORCE:-0}" != "1" ]]; then
    echo "[skip] $ds: $blob already exists (FORCE=1 to redo)"
    continue
  fi

  extra=()
  case "$src" in
    parquet)     extra=(--parquet_dir "$PARQUET_DIR") ;;
    cub_root)    extra=(--cub_root "$CUB_ROOT") ;;
    imagefolder) extra=(--train_dir "$TRAIN_DIR" --test_dir "$TEST_DIR") ;;
  esac

  echo "=================================================================="
  echo "[finetune] $ds  source=$src  epochs=$EPOCHS  -> $blob"
  echo "=================================================================="
  python finetune_aligned.py --dataset "$ds" --source "$src" --model "$MODEL" \
    --epochs "$EPOCHS" --lr "$LR" --batch_size "$BS" --num_workers "$WORKERS" \
    --device "$DEVICE" --output_dir "$OUTDIR" --out_suffix "$SUFFIX" "${extra[@]}" \
    2>&1 | tee "$log"
done

# --------------------------------------------------------------------- summary
echo
echo "=================================================================="
echo "Base-class closed-set top-1 on the test split"
echo "=================================================================="
printf "%-14s %-8s %-8s %-10s %s\n" "dataset" "last" "best" "epochs" "blob"
for ds in $DATASETS; do
  log="$LOGDIR/${ds}.log"
  blob="$OUTDIR/${ds}_${MODEL}_${SUFFIX}.pt"
  if [[ ! -s "$log" ]]; then
    printf "%-14s %-8s %-8s %-10s %s\n" "$ds" "-" "-" "-" "(no log)"
    continue
  fi
  line=$(grep "^\[TEST-FINAL\]" "$log" | tail -1)
  last=$(sed -nE 's/.*last=([0-9.]+).*/\1/p' <<<"$line")
  best=$(sed -nE 's/.*best=([0-9.]+).*/\1/p' <<<"$line")
  nep=$(grep -c "^\[TEST\] epoch=" "$log")
  ok=$([[ -s "$blob" ]] && echo "$blob" || echo "MISSING")
  printf "%-14s %-8s %-8s %-10s %s\n" "$ds" "${last:--}" "${best:--}" "$nep" "$ok"
done
echo
echo "Per-epoch curve:  grep '^\[TEST\]' $LOGDIR/<dataset>.log"
echo "Next:             bash run_search.sh"
