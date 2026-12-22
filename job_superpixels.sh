#!/bin/bash
#SBATCH --job-name=superpixels
#SBATCH --array=0-15                # 16 runs: 0-3 MNIST vanilla, 4-7 CIFAR vanilla, 8-11 MNIST pe_out, 12-15 CIFAR pe_out
#SBATCH --time=1-06:00:00            # per task: one run, capped at max_time=24h by the config, + data/PE loading
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gpus=a100:1                # A100 only (V100 runs crash)
#SBATCH --output=myjob_%A_%a.out     # %A = array job ID, %a = task index
#SBATCH --error=myjob_%A_%a.err

# usage: sbatch job_superpixels.sh   (runs the uncommented 'python' lines of the run script: currently RWPE)
# Every array task runs one line of run_superpixels.sh (task N = N-th line), so each run gets its own GPU and
# time limit: vanilla (PE added to the input only) and pe_out (PE also added, layer-normalized, to
# the output of every Transformer layer but the last).
cd /scratch/work/bosek1/design_choices_GT
source /scratch/work/bosek1/gnn/bin/activate
echo "Running on node: $(hostname)"
nvidia-smi
mkdir -p output/MNIST output/CIFAR

CMD=$(grep '^python' run_superpixels.sh | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$CMD" ] || { echo "no run for task $SLURM_ARRAY_TASK_ID"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: $CMD"
set -o pipefail
eval "$CMD"
