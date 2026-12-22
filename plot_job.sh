#!/bin/bash
#SBATCH --job-name=plots             # name shown in the queue
#SBATCH --time=00:30:00              # max run time (HH:MM:SS)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G                    # CIFAR10/SBM dataset files are 2-2.5 GB and are loaded fully
#SBATCH --gpus=a100:1                     # optional: plotting also works on CPU (remove this line then)
#SBATCH --output=plots_%j.out        # standard output (%j = job ID)
#SBATCH --error=plots_%j.err
#
# Submit (run from the repo root):
#     sbatch plot_job.sh CIFAR10
#     sbatch plot_job.sh ZINC
#     sbatch plot_job.sh all
# DATASET_NAME = ZINC | PATTERN | CLUSTER | MNIST | CIFAR10 | all
# Output: attention_er_plots/<DATASET>/<BN|LN>_<full|sparse>/

if [ $# -eq 0 ]; then
    echo "usage: sbatch plot_job.sh DATASET_NAME   (ZINC | PATTERN | CLUSTER | MNIST | CIFAR10 | all)"
    exit 1
fi

# Go to the repo (sbatch starts in the directory you submitted from)
cd "${SLURM_SUBMIT_DIR:-.}"

# Load Python and activate your conda environment (same as in transformer_job.sh)
# module load mamba
# source activate /scratch/work/$USER/conda/myenv

echo "Running on node: $(hostname)   datasets: $*"
nvidia-smi 2>/dev/null

bash make_plots.sh "$@"
