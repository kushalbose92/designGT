#!/usr/bin/env bash
# =============================================================================
#  Attention vs effective-resistance plots for the LATEST trained LapPE
#  run of a dataset. Only plots; does not train.
#
#      bash make_plots.sh DATASET_NAME
#
#  DATASET_NAME (case-insensitive):
#      ZINC
#      PATTERN   (or SBM_PATTERN)
#      CLUSTER   (or SBM_CLUSTER)
#      MNIST
#      CIFAR10   (or CIFAR)
#      all       -> every dataset above
#  Several at once also works:  bash make_plots.sh ZINC CIFAR10
#
#  For each dataset and each setting (BN/LN x full/sparse graph) it takes the
#  newest LapPE run (highest-epoch, non-empty checkpoint; settings are read from
#  the configs/config_*.txt that main_*.py writes next to the checkpoints) and
#  plots it, plus the same model at random init as a baseline. A setting
#  without a trained run is skipped.
#
#  Output: attention_er_plots/<DATASET>/<BN|LN>_<full|sparse>/
#          main figure: er_vs_attention_R_norm.png
#
#  Optional env vars:
#      PYTHON=/path/to/python   interpreter with torch + dgl  [auto-detected]
#      SEARCH=out               folder with the training outputs
#      EXTRA_ARGS="--max_graphs 500 --layers 1 5 10"   passed to plot_attention_er.py
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")"

ALL=(ZINC SBM_PATTERN SBM_CLUSTER MNIST CIFAR10)
usage() {
    echo "usage: bash $(basename "$0") DATASET_NAME [DATASET_NAME ...]"
    echo "       DATASET_NAME = ZINC | PATTERN | CLUSTER | MNIST | CIFAR10 | all"
    exit 1
}
[ $# -eq 0 ] && usage

SEARCH=${SEARCH:-out}
EXTRA_ARGS=${EXTRA_ARGS:-}

# dataset name as written in the run configs (what main_*.py records)
DATASETS=()
for arg in "$@"; do
    case "$(echo "$arg" | tr '[:lower:]' '[:upper:]')" in
        ZINC)                  DATASETS+=(ZINC) ;;
        PATTERN|SBM_PATTERN)   DATASETS+=(SBM_PATTERN) ;;
        CLUSTER|SBM_CLUSTER)   DATASETS+=(SBM_CLUSTER) ;;
        MNIST)                 DATASETS+=(MNIST) ;;
        CIFAR|CIFAR10)         DATASETS+=(CIFAR10) ;;
        ALL)                   DATASETS+=("${ALL[@]}") ;;
        -H|--HELP)             usage ;;
        *) echo "unknown dataset '$arg'"; usage ;;
    esac
done

# ---- python with torch + dgl ----
if [ -z "${PYTHON:-}" ]; then
    for p in python python3 ../gnn/bin/python; do
        if command -v "$p" >/dev/null 2>&1 && "$p" -c "import torch, dgl" >/dev/null 2>&1; then
            PYTHON=$p; break
        fi
    done
fi
[ -z "${PYTHON:-}" ] && { echo "No python with torch+dgl found; set PYTHON=/path/to/python"; exit 1; }
echo "python: $PYTHON    search: $SEARCH/"

mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1"; }

# all run configs, read once
mapfile_compat() { CONFIGS=(); while IFS= read -r l; do CONFIGS+=("$l"); done; }
mapfile_compat < <(find -L "$SEARCH" -path '*/configs/config_*.txt' 2>/dev/null)

# newest non-empty highest-epoch checkpoint of a run matching
#   $1 dataset  $2 full_graph True/False  $3 BN|LN
find_ckpt() {
    local best="" best_t=0 cfg run dir ck t
    for cfg in ${CONFIGS[@]+"${CONFIGS[@]}"}; do
        grep -q "Dataset: $1,"          "$cfg" || continue
        grep -q "'ctgt_flag': 'True'"   "$cfg" && continue   # skip old CTGT runs
        grep -q "'full_graph': '$2'"    "$cfg" || continue
        if [ "$3" = "LN" ]; then grep -q "'layer_norm': True" "$cfg" || continue
        else                     grep -q "'batch_norm': True" "$cfg" || continue; fi
        run=$(basename "$cfg" .txt); run=${run#config_}
        dir="$(dirname "$(dirname "$cfg")")/checkpoints/$run/RUN_"
        ck=$(ls "$dir"/epoch_*.pkl 2>/dev/null | sed 's/.*epoch_\([0-9]*\)\.pkl$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
        [ -n "$ck" ] && [ -s "$ck" ] || continue        # no / empty checkpoint
        t=$(mtime "$ck")
        if [ "$t" -gt "$best_t" ]; then best=$ck; best_t=$t; fi
    done
    echo "$best"
}

DONE=(); FAILED=(); SKIPPED=()
for DATASET in "${DATASETS[@]}"; do
    for NORM in BN LN; do
        for GTYPE in full sparse; do
            [ "$GTYPE" = full ] && FULL=True || FULL=False
            tag="$DATASET ${NORM}_${GTYPE}"
            LAPPE=$(find_ckpt "$DATASET" "$FULL" "$NORM")
            if [ -z "$LAPPE" ]; then SKIPPED+=("$tag"); continue; fi
            OUT="attention_er_plots/$DATASET/${NORM}_${GTYPE}"

            echo
            echo "=================== $DATASET   $NORM   $GTYPE graph ==================="
            echo "LapPE: $LAPPE"
            # --gpu uses CUDA only if available, so it is safe on CPU machines too
            if $PYTHON plot_attention_er.py --ckpt "$LAPPE" --labels LapPE --with_init \
                   --gpu --out_dir "$OUT" $EXTRA_ARGS; then
                DONE+=("$tag -> $OUT/")
            else
                FAILED+=("$tag")
            fi
        done
    done
done

echo
echo "=============================== summary ==============================="
for x in ${DONE[@]+"${DONE[@]}"};       do echo "  plotted : $x"; done
for x in ${FAILED[@]+"${FAILED[@]}"};   do echo "  FAILED  : $x"; done
for x in ${SKIPPED[@]+"${SKIPPED[@]}"}; do echo "  no runs : $x"; done
[ ${#FAILED[@]} -eq 0 ]
