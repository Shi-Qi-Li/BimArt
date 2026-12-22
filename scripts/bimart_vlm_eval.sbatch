#!/bin/bash
#SBATCH --job-name=bimart-vlm
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the BimArt repository root.}"

if command -v conda >/dev/null; then
    eval "$(conda shell.bash hook)"
else
    source /sw/eb/sw/Anaconda3/2026.07-1/etc/profile.d/conda.sh
fi
conda activate qwen4
set -u
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

exec python -u quant_eval/vlm_eval.py "$@"
