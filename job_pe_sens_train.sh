#!/bin/bash
#SBATCH --job-name=pe_sens_train
#SBATCH --array=0-7                  # 2 datasets x 2 models x 2 PE dims
#SBATCH --time=12:00:00              # earlier runs: ZINC ~50 min, CIFAR10 ~65 min
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=a100:1
#SBATCH --output=myjob_%A_%a.out
#SBATCH --error=myjob_%A_%a.err
# Trains the models for the PE-sensitivity comparison (pe_sens.md): vanilla vs pe_out, BN,
# sparse attention, LapPE, seed 41.
#   pos_enc_dim from the config (ZINC 8, CIFAR10 6): for the spec case and case 1
#   pos_enc_dim 64 (= hidden_dim):                    for case 2 (ZINC graphs zero-padded)
# Checkpoints: out/<DATASET>_<model>[_k64]_pe_sensitivity/

cd /scratch/work/bosek1/design_choices_GT
source /scratch/work/bosek1/gnn/bin/activate
set -o pipefail
echo "Running on node: $(hostname)   task $SLURM_ARRAY_TASK_ID"
nvidia-smi

i=$SLURM_ARRAY_TASK_ID
DATASETS=(ZINC CIFAR10); MODELS=(vanilla pe_out); KS=(default 64)
D=${DATASETS[$((i / 4))]}; M=${MODELS[$(((i / 2) % 2))]}; K=${KS[$((i % 2))]}
[ $M = pe_out ] && PE_OUT=True || PE_OUT=False
if [ $K = 64 ]; then KARG="--pos_enc_dim 64"; TAG="_k64"; else KARG=""; TAG=""; fi
if [ $D = ZINC ]; then
  MAIN=main_molecules_graph_regression.py; CFG=ZINC_LapPE_BN.json; LOG=output/ZINC/zinc
else
  MAIN=main_superpixels_graph_classification.py; CFG=CIFAR_LapPE_BN.json; LOG=output/CIFAR/cifar
fi
mkdir -p output/ZINC output/CIFAR
echo "$D  $M  pos_enc_dim=$K"
python $MAIN --config $CFG --seed 41 --full_graph False --er False --lwi False --pe_out $PE_OUT $KARG \
    --out_dir out/${D}_${M}${TAG}_pe_sensitivity/ 2>&1 | tee ${LOG}_${M}${TAG}_pe_sens_train.txt
