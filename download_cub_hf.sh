#!/usr/bin/env bash
# =============================================================================
# download_cub_hf.sh — 用 hf-mirror 预下载 cassiekang/cub200_dataset
# 下载后 load_dataset 会命中本地缓存,训练时无需联网。
#
# 用法:  bash download_cub_hf.sh
#        LOCAL_DIR=~/data/cub200 bash download_cub_hf.sh
# =============================================================================
set -euo pipefail

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
LOCAL_DIR=${LOCAL_DIR:-./data/cub200}
echo "[hf] endpoint=$HF_ENDPOINT  local_dir=$LOCAL_DIR"

# 确保有 huggingface-cli
# pip install -U "huggingface_hub[cli]" --quiet 2>/dev/null || true

# Download only the train and test parquet shards.
hf download cassiekang/cub200_dataset \
  --repo-type dataset --include "train-*.parquet" "test-*.parquet" --local-dir "$LOCAL_DIR"

echo ""
echo "[done] 下载到 $LOCAL_DIR"
echo "验证:python -c \"from datasets import load_dataset; d=load_dataset('parquet', data_files={'train':'$LOCAL_DIR/train-*.parquet','test':'$LOCAL_DIR/test-*.parquet'}); print(d)\""
echo ""
echo "之后训练直接:export HF_ENDPOINT=$HF_ENDPOINT; CUB200_SOURCE=parquet PARQUET_DIR=$LOCAL_DIR DATASETS=cub200 bash run_finetune.sh"
