#!/bin/bash
#SBATCH --job-name=pe_sens_scores
#SBATCH --array=0-5                  # 2 datasets x 3 cases
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=a100:1
#SBATCH --output=myjob_%A_%a.out
#SBATCH --error=myjob_%A_%a.err
# PE sensitivity (pe_sens.md) of vanilla vs pe_out, trained and untrained, for one dataset and
# one case per task. All four models of a task run on ONE node (identical LapPE values).
#   spec   : S w.r.t. raw PE (config pos_enc_dim), F w.r.t. raw / categorical-embedded features
#   case 1 : S w.r.t. P = embedding_p(p), F w.r.t. embedding_h(x)        (both d-dim)
#   case 2 : raw PE with pos_enc_dim = hidden_dim = 64, F w.r.t. embedding_h(x)
# trained: all test graphs (ZINC 1000; CIFAR10 a fixed random 1000 of 10000), finite-difference check
# untrained: 100 test graphs (a subset of the 1000), random init (seed 0)
# Plots (+ their numerical data, see plot_pe_sensitivity.py --data) in results/<DATASET>/:
#   per model; compare_vanilla_vs_pe_out<suf>; ..._untrained; compare_trained_vs_untrained<suf>

cd /scratch/work/bosek1/design_choices_GT
source /scratch/work/bosek1/gnn/bin/activate
set -o pipefail
echo "Running on node: $(hostname)   task $SLURM_ARRAY_TASK_ID"
nvidia-smi

i=$SLURM_ARRAY_TASK_ID
DATASETS=(ZINC CIFAR10); CASES=(spec case1 case2)
D=${DATASETS[$((i / 3))]}; C=${CASES[$((i % 3))]}
if [ $D = ZINC ]; then CFG=ZINC_LapPE_BN.json; LOG=output/ZINC/zinc; else CFG=CIFAR_LapPE_BN.json; LOG=output/CIFAR/cifar; fi
case $C in
  spec)  ARGS="";                                      TAG="";     SUF="" ;;
  case1) ARGS="--pe_leaf embedded --feat_leaf embedded"; TAG="";   [ $D = ZINC ] && SUF="_Pemb" || SUF="_Pemb_Xemb" ;;
  case2) ARGS="--pos_enc_dim 64 --feat_leaf embedded";  TAG="_k64"; [ $D = ZINC ] && SUF="_k64"  || SUF="_Xemb_k64" ;;
esac
mkdir -p output/ZINC output/CIFAR
echo "$D  $C"

for M in vanilla pe_out; do
  python pe_sensitivity.py --config $CFG --model $M --ckpt_dir out/${D}_${M}${TAG}_pe_sensitivity/ \
      --num_graphs 1000 --check $ARGS 2>&1 | tee ${LOG}_${M}_${C}_pe_sens_scores.txt || exit 1
  python pe_sensitivity.py --config $CFG --model $M --untrained --num_graphs 100 $ARGS \
      2>&1 | tee ${LOG}_${M}_${C}_untrained_pe_sens_scores.txt || exit 1
done

R=results/$D; B=$R/GT_LapPE_BN_sparse
V=${B}_vanilla$SUF; P=${B}_pe_out$SUF; N=${SUF:-_spec}
for X in $V $P ${V}_untrained ${P}_untrained; do python plot_pe_sensitivity.py --dirs $X; done
python plot_pe_sensitivity.py --dirs $P --stats preinj
python plot_pe_sensitivity.py --dirs ${P}_untrained --stats preinj
python plot_pe_sensitivity.py --dirs $V $P --out_dir $R/compare_vanilla_vs_pe_out$N
python plot_pe_sensitivity.py --dirs ${V}_untrained ${P}_untrained --out_dir $R/compare_vanilla_vs_pe_out${N}_untrained
python plot_pe_sensitivity.py --dirs $V $P ${V}_untrained ${P}_untrained --out_dir $R/compare_trained_vs_untrained$N
