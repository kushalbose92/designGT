#!/usr/bin/env bash
# =============================================================================
#  Plots: attention scores vs effective resistance, from saved checkpoints.
#  Run AFTER training (e.g. run_zinc.sh). Independent of the training code.
#
#      bash plot_attention_er.sh ZINC          # LapPE (+ LapPE at random init)
#      bash plot_attention_er.sh SBM_PATTERN   # other datasets: SBM_PATTERN, SBM_CLUSTER
#
#  For every setting below it finds the NEWEST trained LapPE run
#  with the given norm (BN/LN) and graph type (full/sparse), using the
#  configs/config_*.txt that main_*.py writes next to the checkpoints, takes the
#  highest-epoch checkpoint, and calls plot_attention_er.py.
#  Settings without trained runs are skipped. Comment out lines you don't need.
#
#  Output: attention_er_plots/<DATASET>/<BN|LN>_<full|sparse>/
#          (main figure: er_vs_attention_R_norm.png)
# =============================================================================
cd "$(dirname "$0")"

DATASET=${1:-ZINC}
PYTHON=${PYTHON:-python}
SEARCH=${SEARCH:-out}          # where the training outputs are
EXTRA_ARGS=${EXTRA_ARGS:-}     # e.g. EXTRA_ARGS="--gpu --max_graphs 500"

# newest checkpoint of a run: $1 = full_graph (True/False), $2 = BN|LN
find_ckpt() {
    local best="" best_t=0 cfg run dir ck t
    while IFS= read -r cfg; do
        grep -q "Dataset: $DATASET,"       "$cfg" || continue
        grep -q "'ctgt_flag': 'True'"      "$cfg" && continue   # skip old CTGT runs
        grep -q "'full_graph': '$1'"       "$cfg" || continue
        if [ "$2" = "LN" ]; then grep -q "'layer_norm': True" "$cfg" || continue
        else                     grep -q "'batch_norm': True" "$cfg" || continue; fi
        run=$(basename "$cfg" .txt); run=${run#config_}
        dir="$(dirname "$(dirname "$cfg")")/checkpoints/$run/RUN_"
        ck=$(ls "$dir"/epoch_*.pkl 2>/dev/null | sed 's/.*epoch_\([0-9]*\)\.pkl$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
        [ -z "$ck" ] && continue
        t=$(stat -c %Y "$ck" 2>/dev/null || stat -f %m "$ck")
        if [ "$t" -gt "$best_t" ]; then best=$ck; best_t=$t; fi
    done < <(find "$SEARCH" -path '*/configs/config_*.txt' 2>/dev/null)
    echo "$best"
}

# one setting: $1 = BN|LN, $2 = full|sparse
plot_setting() {
    local norm=$1 gtype=$2 full lappe
    [ "$gtype" = "full" ] && full=True || full=False
    lappe=$(find_ckpt "$full" "$norm")
    echo "=================== $DATASET  $norm  $gtype graph ==================="
    if [ -z "$lappe" ]; then
        echo "no trained run found -> skipped"; return
    fi
    echo "LapPE: $lappe"
    $PYTHON plot_attention_er.py --ckpt "$lappe" --labels LapPE --with_init \
        --out_dir "attention_er_plots/$DATASET/${norm}_${gtype}" $EXTRA_ARGS
}


# ------------------------------- settings ----------------------------------
plot_setting BN full
plot_setting BN sparse
plot_setting LN full
plot_setting LN sparse


# ------------------------- explicit checkpoints ----------------------------
# To plot specific checkpoints instead, call plot_attention_er.py directly, e.g.
# $PYTHON plot_attention_er.py \
#     --ckpt out/ZINC_sparse_LapPE_LN/checkpoints/<RUN_A>/RUN_/epoch_N.pkl \
#            out/ZINC_sparse_LapPE_LN/checkpoints/<RUN_B>/RUN_/epoch_M.pkl \
#     --labels LapPE LapPE+ER --with_init --out_dir attention_er_plots/ZINC/custom
# Other options: --layers 1 5 10   --max_graphs 1000   --example_graph 41   --gpu
