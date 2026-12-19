#!/bin/bash
#SBATCH --job-name=bimart-short-eval
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the BimArt repository root.}"
experiment_dir=${1:-experiments/short_inference/test10}
npy_dir=eval_output/test_inference
prefix=evaluation
metrics_dir="$experiment_dir/metrics"

if [[ ! -d "$experiment_dir/$npy_dir" ]]; then
    printf 'Missing evaluation input directory: %s\n' "$experiment_dir/$npy_dir" >&2
    exit 1
fi

set +u
if command -v conda >/dev/null; then
    eval "$(conda shell.bash hook)"
else
    source /sw/eb/sw/Anaconda3/2026.07-1/etc/profile.d/conda.sh
fi
conda activate bimart_env
set -u
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

python -u quant_eval/bimart_metrics.py \
    --experiment_dir "$experiment_dir" \
    --npy_dir "$npy_dir" \
    --run_multimodality \
    --prefix "$prefix"

python - "$metrics_dir/$prefix/all_$prefix.txt" "$metrics_dir/evaluation.json" <<'PY'
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

report, destination = map(Path, sys.argv[1:])
values = dict(line.split(": ", 1) for line in report.read_text().splitlines())
metric_names = ("APD_multi", "Penetration_1cm", "Accel", "Contact", "Articulation")
results = {name: float(values[name]) for name in metric_names}
results["Num_Batches"] = int(values["Num_Batches"])
results["Category"] = values["Category"]
contents = json.dumps(results, indent=2, allow_nan=False) + "\n"

with NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as temporary:
    temporary.write(contents)
Path(temporary.name).replace(destination)
print(f"Saved metrics to {destination}")
PY
