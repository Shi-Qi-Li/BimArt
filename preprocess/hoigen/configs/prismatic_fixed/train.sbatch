#!/bin/bash
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source /sw/eb/sw/Anaconda3/2026.07-1/etc/profile.d/conda.sh
conda activate bimart_env
set -u
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
echo "Training $1 $2 on $(hostname) at $(date -u)"
python -m preprocess.hoigen.configs.prismatic_fixed.run "$1" "$2"
