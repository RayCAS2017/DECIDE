# DECIDE

Research code for **When to Commit in Continual Generalized Category Discovery** (AAAI 2027).

Rehearsal-free continual generalized category discovery with NIW conjugate Gaussian
experts. Old-class experts are immutable, so accuracy on the initially labeled classes
can only be perturbed by the appended new experts, never by rewriting old ones.

## Layout

```
finetune_aligned.py   Stage 1: VB-CGCD-aligned base-session fine-tuning + extraction
continual_cgcd.py     Stage 2: NIW base fit + continual sessions + metrics
niw_cgcd.py           NIW engine, one session step, GCD accuracy
data_splits.py        protocol constants and index splits
run_finetune.sh       Stage 1 driver, reports base-class test accuracy
run_final.sh          Stage 2 driver, best config per dataset over three seeds
download_cub_hf.sh   download CUB-200 parquet shards
requirements.txt    pinned dependencies
```

## Setup

Use Bash and a Python 3.10–3.12 environment. Stage 1 uses a GPU by default; set
`DEVICE=cuda:0` if you have a single visible GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Stage 1 needs access to the selected datasets and pretrained backbone. The
scripts default to a Hugging Face mirror; set `HF_ENDPOINT=https://huggingface.co`
to use the official Hub. CUB-200 defaults to local parquet shards; prepare them
with `bash download_cub_hf.sh` before including `cub200` in Stage 1, or use
the local CUB-200 directory option below.

## Workflow

```bash
DEVICE=cuda:0 bash run_finetune.sh  # Stage 1: fine-tune + extract features, all datasets
bash run_final.sh             # Stage 2: best config per dataset, three seeds each
```

`run_finetune.sh` writes `features/<dataset>_<model>_perf_aligned.pt` and prints the
closed-set top-1 on the test split restricted to the base classes. It does not run the continual stage.

`run_final.sh` runs the tuned configuration for each dataset over split seeds 0/1/2 and
prints a three-seed mean +/- std table. Report the three-seed mean.

### Running one dataset

`run_finetune.sh` takes datasets through the `DATASETS` variable; `run_final.sh` takes
them as positional arguments:

```bash
DATASETS="cub200" bash run_finetune.sh        # Stage 1, one dataset
bash run_final.sh cub200                       # Stage 2, one dataset
bash run_final.sh cifar100 tinyimagenet        # Stage 2, a subset
SEEDS="0" bash run_final.sh cifar100           # single seed
FORCE=1 bash run_final.sh cub200               # ignore cached logs
```

## Datasets

| dataset | classes | base | increment | labeled/base class | source |
|---|---|---|---|---|---|
| cifar100 | 100 | 50 | 10 | 400 | `uoft-cs/cifar100` |
| imagenet100 | 100 | 50 | 10 | 1000 | `clane9/imagenet-100` |
| tinyimagenet | 200 | 100 | 20 | 400 | `zh-plus/tiny-imagenet` |
| cub200 | 200 | 100 | 20 | 25 | `cassiekang/cub200_dataset` |

Data source per dataset is set with `<DATASET>_SOURCE` (uppercased name):

```bash
CUB200_SOURCE=parquet  PARQUET_DIR=./data/cub200         DATASETS="cub200" bash run_finetune.sh
CUB200_SOURCE=cub_root CUB_ROOT=/data/CUB_200_2011       DATASETS="cub200" bash run_finetune.sh
CIFAR100_SOURCE=imagefolder TRAIN_DIR=... TEST_DIR=...   DATASETS="cifar100" bash run_finetune.sh
```

CUB uses VB-CGCD's label map: class-name strings sorted alphabetically and numbered
0..199, which is not the raw 1..200 id order. A different map selects a different
"base 100".

## Best configurations

To run one configuration directly:

```bash
python continual_cgcd.py --blob features/cifar100_dino_vitb16_perf_aligned.pt \
    --dataset cifar100 --pca_dim 256 --niw_nu0 600 --refine_rounds 1 \
    --gmm_cov full --cluster_method kmeans --gmm_ninit 10 \
    --new_prior_boost 1.0 --niw_kappa0 1.0 \
    --anchor_mode none --em_scope all --no-niw_refine_old \
    --test_prior uniform --niw_prior shared --split_seed 0
```

## Metrics

`continual_cgcd.py` prints per session

```
[NIW-RESULT] stage=t All=.. Old=.. Novel=.. S0=..
```

where `Old` is accuracy on the fixed initially labeled classes and `Novel` is accuracy
on all classes discovered so far. It then prints

```
[METRIC] Mf=..  Md=..
```

with `M_f = max_t { ACC^0_init - ACC^t_init }` and `M_d = mean_t Novel^(t)`, the `max`
taken over sessions as in the maximum-forgetting metric. `ACC^t_init` is exactly the
`Old` column, so `M_f` can be recomputed by hand from the printed trajectory.

Some prior work reports `Old` on all previously seen classes and `Novel` on the
current session only. `All` is identical under both conventions; `Old` and `Novel` are
not. Whichever convention you report, state it and keep it consistent with the numbers
you compare against.

## Supervised ceiling

Same features, same PCA, same splits, same NIW priors, same immutable old experts, with
new experts formed from ground-truth labels instead of clustering:

```bash
bash run_final.sh --oracle          # all datasets
bash run_final.sh cub200 --oracle   # one dataset
```

`M_f` and `M_d` come out of the same code path as the main run, so the ceiling row is
directly comparable to the method row.
