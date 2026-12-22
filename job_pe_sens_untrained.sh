#!/bin/bash
#SBATCH --job-name=pe_sens_untrained
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=a100:1
#SBATCH --output=myjob_%j.out
#SBATCH --error=myjob_%j.err
# PE sensitivity (pe_sens.md) of UNTRAINED (random init, seed 0) vanilla and pe_out GTs,
# ZINC and CIFAR10, BN, sparse attention, LapPE, 100 test graphs, for the three leaf cases:
#   spec   : S w.r.t. raw PE (config pos_enc_dim), F w.r.t. raw / categorical-embedded features
#   case 1 : S w.r.t. P = embedding_p(p), F w.r.t. embedding_h(x)       (both d-dim)
#   case 2 : raw PE with pos_enc_dim = hidden_dim = 64, F w.r.t. embedding_h(x)
# One node for all runs, so the LapPE values are identical across models.
# Results: results/<DATASET>/GT_LapPE_BN_sparse_<model><case suffix>_untrained/ and compare_* plots.

cd /scratch/work/bosek1/design_choices_GT
source /scratch/work/bosek1/gnn/bin/activate
set -o pipefail
echo "Running on node: $(hostname)"
nvidia-smi
mkdir -p output/ZINC output/CIFAR

declare -A CASE_ARGS=( [spec]="" [case1]="--pe_leaf embedded --feat_leaf embedded" [case2]="--pos_enc_dim 64 --feat_leaf embedded" )
declare -A CFG=( [ZINC]=ZINC_LapPE_BN.json [CIFAR10]=CIFAR_LapPE_BN.json )
declare -A LOG=( [ZINC]=output/ZINC/zinc [CIFAR10]=output/CIFAR/cifar )

for D in ZINC CIFAR10; do
  for C in spec case1 case2; do
    for M in vanilla pe_out; do
      echo "=== $D  $C  $M (untrained)"
      python pe_sensitivity.py --config ${CFG[$D]} --model $M --untrained --num_graphs 100 ${CASE_ARGS[$C]} \
          2>&1 | tee ${LOG[$D]}_${M}_${C}_untrained_pe_sens_scores.txt || exit 1
    done
  done
done

# plots: per model, and vanilla vs pe_out per case
for D in ZINC CIFAR10; do
  for C in spec case1 case2; do
    case $C in
      spec)  SUF="" ;;
      case1) [ $D = ZINC ] && SUF="_Pemb" || SUF="_Pemb_Xemb" ;;
      case2) [ $D = ZINC ] && SUF="_k64"  || SUF="_Xemb_k64" ;;
    esac
    V=results/$D/GT_LapPE_BN_sparse_vanilla${SUF}_untrained
    P=results/$D/GT_LapPE_BN_sparse_pe_out${SUF}_untrained
    python plot_pe_sensitivity.py --dirs $V
    python plot_pe_sensitivity.py --dirs $P
    python plot_pe_sensitivity.py --dirs $V $P --out_dir results/$D/compare_vanilla_vs_pe_out${SUF:-_spec}_untrained
  done
done
