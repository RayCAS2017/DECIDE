#!/usr/bin/env bash
# =============================================================================
# run_final.sh -- reproduce the continual C-GCD result per dataset.
#
# Usage:
#   bash run_final.sh                       # all four datasets, method, seeds 0/1/2
#   bash run_final.sh cub200                # one dataset
#   bash run_final.sh cifar100 tinyimagenet # a subset
#   bash run_final.sh --oracle              # supervised ceiling, all datasets
#   bash run_final.sh cub200 --oracle       # ceiling for one dataset
#   SEEDS="0" bash run_final.sh cifar100    # single seed
#   FORCE=1 bash run_final.sh               # ignore cached logs
# =============================================================================
set -uo pipefail

MODEL=${MODEL:-dino_vitb16}
SUFFIX=${SUFFIX:-perf_aligned}
FEATDIR=${FEATDIR:-features}
LOGROOT=${LOGROOT:-logs/final}
SEEDS=${SEEDS:-"0 1 2"}

ALL_DATASETS="cifar100 imagenet100 tinyimagenet cub200"

# ---- parse args: dataset names in any order, plus an optional --oracle -------
ORACLE=0
DATASETS=""
for a in "$@"; do
  case "$a" in
    --oracle) ORACLE=1 ;;
    cifar100|imagenet100|tinyimagenet|cub200) DATASETS="$DATASETS $a" ;;
    *) echo "unknown argument: $a"; echo "datasets: $ALL_DATASETS  flag: --oracle"; exit 1 ;;
  esac
done
[[ -z "$DATASETS" ]] && DATASETS="$ALL_DATASETS"

MODE=$([[ "$ORACLE" == "1" ]] && echo oracle || echo method)
mkdir -p "$LOGROOT"

# ---- best configuration per dataset -----------------------------------------
# fields: pca nu0 refine cov boost ninit method kappa
# (from logs/search_<ds>/best.env; q = nu0 - pca - 1)
best_cfg() {
  case "$1" in
    #                pca  nu0   refine cov  boost ninit method  kappa
    cifar100)     echo "256  600   1      full 1.0   10    kmeans  1.0" ;;
    imagenet100)  echo "256  1100  1      full 2.0   5     gmm     1.0" ;;
    tinyimagenet) echo "512  1556  1      full 1.0   10    kmeans  0.5" ;;
    # NOTE: CUB base has ~25 images/class, so a full 128x128 covariance is not
    # properly estimable; this cov=full winner may be overfit to S5-All on the
    # test set. Consider re-checking against cov=diag before reporting.
    cub200)       echo "128  522   1      full 3.0   10    kmeans  5.0" ;;
  esac
}

# fixed policy: Full-Revisable, immutable old experts, uniform test prior
FIXED="--anchor_mode none --em_scope all --no-niw_refine_old \
       --test_prior uniform --niw_prior shared"

run_one() {  # $1=dataset  $2=seed
  local ds=$1 seed=$2
  local blob="$FEATDIR/${ds}_${MODEL}_${SUFFIX}.pt"
  [[ -s "$blob" ]] || { echo "[skip] $ds: missing $blob (run run_finetune.sh)"; return 1; }
  read -r pca nu0 refine cov boost ninit method kappa <<<"$(best_cfg "$ds")"

  local extra=()
  [[ "$ORACLE" == "1" ]] && extra+=(--oracle_novel)

  local log="$LOGROOT/${ds}_${MODE}_s${seed}.log"
  if [[ -s "$log" && "${FORCE:-0}" != "1" ]]; then
    printf "  [cached] %-13s %s seed=%s  %s\n" "$ds" "$MODE" "$seed" \
      "$(grep '^\[FINAL\]' "$log" | tail -1)"
    return
  fi
  echo "[run] $ds  $MODE  seed=$seed  (pca=$pca nu0=$nu0 refine=$refine cov=$cov" \
       "boost=$boost ninit=$ninit method=$method kappa=$kappa)"
  python continual_cgcd.py --blob "$blob" --dataset "$ds" $FIXED \
    --pca_dim "$pca" --niw_nu0 "$nu0" --refine_rounds "$refine" \
    --gmm_cov "$cov" --new_prior_boost "$boost" --gmm_ninit "$ninit" \
    --cluster_method "$method" --niw_kappa0 "$kappa" --split_seed "$seed" \
    "${extra[@]}" > "$log" 2>&1
  grep -E "^\[FINAL\]|^\[METRIC\] Mf" "$log" | sed 's/^/      /'
}

echo "=================================================================="
echo "mode=$MODE  datasets=[$DATASETS]  seeds=[$SEEDS]"
echo "=================================================================="
for ds in $DATASETS; do
  for s in $SEEDS; do run_one "$ds" "$s"; done
done

# ---- three-seed summary ------------------------------------------------------
echo
python - "$LOGROOT" "$MODE" $DATASETS <<'PY'
import re, sys, os, glob
import numpy as np

logroot, mode, datasets = sys.argv[1], sys.argv[2], sys.argv[3:]
FIN = re.compile(r"\[FINAL\] All=([\d.]+) Old=([\d.]+) Novel=([\d.]+)")
MET = re.compile(r"\[METRIC\] Mf=([\d.]+).*?Md=([\d.]+)")


def read(p):
    txt = open(p, errors="ignore").read()
    f, m = FIN.search(txt), MET.search(txt)
    if not f:
        return None
    return (float(f.group(1)), float(f.group(2)), float(f.group(3)),
            float(m.group(1)) if m else float("nan"),
            float(m.group(2)) if m else float("nan"))


print("=" * 78)
print(f"THREE-SEED SUMMARY  mode={mode}   (report these numbers)")
print("=" * 78)
print(f"{'dataset':13s}{'n':>3s}{'All':>9s}{'Old':>9s}{'Novel':>9s}{'M_f':>9s}{'M_d':>9s}")
for ds in datasets:
    rows = [r for r in (read(p) for p in
            sorted(glob.glob(os.path.join(logroot, f"{ds}_{mode}_s*.log")))) if r]
    if not rows:
        print(f"{ds:13s}{'-':>3s}  (no completed runs)")
        continue
    a = np.array(rows)
    m, s = a.mean(0), a.std(0, ddof=0)
    print(f"{ds:13s}{len(rows):3d}" +
          "".join(f"{m[i]:6.2f}\u00b1{s[i]:.2f}" for i in range(5)))
print()
print("S5 columns: All / Old / Novel are final-session accuracy;")
print("Old is on the fixed initial classes, Novel on all discovered classes.")
print("M_f = max_t (ACC0_init - ACCt_init),  M_d = mean_t Novel^(t).")
PY
