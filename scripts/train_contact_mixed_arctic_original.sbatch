#!/bin/bash
#SBATCH --job-name=bimart-contact-mixed-arctic-original
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=512G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=experiments/contact_model_mixed_arctic_original/train.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the BimArt repository root.}"

# Conda activation scripts can reference unset environment variables.
set +u
if command -v conda >/dev/null; then
    eval "$(conda shell.bash hook)"
else
    source /sw/eb/sw/Anaconda3/2026.07-1/etc/profile.d/conda.sh
fi
conda activate bimart_env
set -u

exec python -u preprocess/hoigen/run_bimart.py train_contact_mixed \
    --yaml_file "${1:-preprocess/hoigen/configs/train_contact_mixed_arctic_original.yaml}"
