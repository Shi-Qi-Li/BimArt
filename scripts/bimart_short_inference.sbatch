#!/bin/bash
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G

set -euo pipefail
shopt -s nullglob

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'USAGE'
Usage: bash scripts/bimart_short_inference.sbatch [--dry-run] [--pair 0-4] RUN_NAME [PILOT_WINDOW ...]

With a run name, submit missing clip pairs for every test window.
With pilot window IDs, submit clips 0 and 1 for just those windows.
Use --pair N to submit only clips 2N and 2N+1.
Reuse the same run name to keep pilot outputs and retry missing clips.
Slurm controls concurrency by default. Set BIMART_MAX_PARALLEL for an explicit cap.
USAGE
}

clip_complete() {
    local window=$1 clip=$2 html stem motion footer
    for html in "$run_dir/html/test_inference/${window}_batch"*"_run$clip.html"; do
        stem="${html##*/}"
        motion="$run_dir/eval_output/test_inference/${stem%.html}_kp.npy"
        [[ -f "$motion" && -s "$motion" && -f "$html" && -s "$html" ]] || continue
        # Stock inference writes the motion file before saving the visualization.
        footer=$(tail -c 4096 -- "$html") || continue
        if [[ "$footer" =~ '</html>'[[:space:]]*$ ]]; then
            return 0
        fi
    done
    return 1
}

pair_complete() {
    local window=$1 pair=$2
    clip_complete "$window" "$((2 * pair))" && clip_complete "$window" "$((2 * pair + 1))"
}

worker() (
    run_dir=$1
    local checkpoint_dir=$2 pair=$3 task_id=${SLURM_ARRAY_TASK_ID:-} window
    local start stop clip config_dir
    local -a windows
    mapfile -t windows < "$run_dir/windows.txt"
    [[ "$task_id" =~ ^[0-9]+$ && "$task_id" -lt "${#windows[@]}" && "$pair" =~ ^[0-4]$ ]] ||
        fail "Invalid Slurm task index or clip pair."
    window="${windows[task_id]}"
    [[ "$window" =~ ^[A-Za-z0-9_]+_s[0-9]+_[0-9]+$ ]] || fail "Invalid window ID: $window"
    start=$((2 * pair))
    stop=$((start + 2))
    if clip_complete "$window" "$start"; then
        start=$((start + 1))
    fi
    if clip_complete "$window" "$((stop - 1))"; then
        stop=$((stop - 1))
    fi
    if (( start == stop )); then
        printf 'Already complete: %s clips %s and %s\n' "$window" "$((2 * pair))" "$((2 * pair + 1))"
        return
    fi

    [[ -s "$checkpoint_dir/motion.pth" && -s "$checkpoint_dir/contact.pth" ]] ||
        fail "Missing staged motion or contact checkpoint."
    for ((clip = start; clip < stop; clip++)); do
        rm -f -- "$run_dir/eval_output/test_inference/${window}_batch"*"_run${clip}_kp.npy" \
            "$run_dir/html/test_inference/${window}_batch"*"_run$clip.html"
    done

    # Conda activation scripts can reference unset environment variables.
    set +u
    if command -v conda >/dev/null; then
        eval "$(conda shell.bash hook)"
    else
        source /sw/eb/sw/Anaconda3/2026.07-1/etc/profile.d/conda.sh
    fi
    conda activate bimart_env
    set -u
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

    config_dir=$(mktemp -d "${TMPDIR:-/tmp}/bimart-inference.XXXXXX")
    trap 'rm -f -- "$config_dir/inference.yaml" "$config_dir/contact.yaml"; rmdir -- "$config_dir"' EXIT
    python - "$config_dir" "$run_dir" "$checkpoint_dir" "$start" "$stop" <<'BIMART_CONFIG'
from pathlib import Path
import sys

import yaml

config_dir, run_dir, checkpoint_dir = map(Path, sys.argv[1:4])
start, stop = map(int, sys.argv[4:])
contact_config = {
    "inherit": "config_files/contact_inference.yaml",
    "load_pretrained": True,
    "pretrained_model_path": str(checkpoint_dir / "contact.pth"),
}
inference_config = {
    "inherit": "config_files/bimart_inference.yaml",
    "save_root_dir": str(run_dir.parent),
    "exp_name": run_dir.name,
    "train": {"pretrain_model_name": str(checkpoint_dir / "motion.pth")},
    "viz": {"viz_prefix": "inference"},
    "test": {
        "start_sample": start,
        "n_sample": stop,
        "eval_batch_size": 1,
        "save_output": True,
        "contact_config_file": str(config_dir / "contact.yaml"),
    },
}
(config_dir / "contact.yaml").write_text(yaml.safe_dump(contact_config))
(config_dir / "inference.yaml").write_text(yaml.safe_dump(inference_config))
BIMART_CONFIG
    python -u inference/bimart_inference.py --target_filename "$window" \
        --config_file "$config_dir/inference.yaml"
    pair_complete "$window" "$pair" || fail "Missing clip outputs for $window in pair $pair."
)

stage_checkpoint() (
    local model=$1 digest=$2 dest="$checkpoint_dir/$1.pth" temporary
    local relative_path="experiments/${model}_model_pretrained/model_final.pth"
    local release=379eaff3c13a8f034b026c8470c621be66e91369
    if printf '%s  %s\n' "$digest" "$dest" | sha256sum --check --status; then
        return
    fi

    temporary=$(mktemp "$dest.XXXXXX")
    trap 'rm -f -- "$temporary"' EXIT
    if printf '%s  %s\n' "$digest" "$relative_path" | sha256sum --check --status; then
        cp -- "$relative_path" "$temporary"
    else
        printf 'Downloading the %s checkpoint.\n' "$model"
        curl --fail --location --silent --show-error --retry 2 --connect-timeout 15 --max-time 600 \
            --output "$temporary" "https://media.githubusercontent.com/media/RosettaWYzhang/BimArt/$release/$relative_path"
    fi
    printf '%s  %s\n' "$digest" "$temporary" | sha256sum --check
    mv -f -- "$temporary" "$dest"
)

if [[ ${1:-} == --worker ]]; then
    shift
    worker "$@"
    exit
fi

dry_run=false
only_pair=
while [[ ${1:-} == -* ]]; do
    case $1 in
        --help|-h) usage; exit ;;
        --dry-run) dry_run=true; shift ;;
        --pair)
            [[ ${2:-} =~ ^[0-4]$ ]] || fail "--pair must be an integer from 0 to 4."
            only_pair=$2
            shift 2
            ;;
        *) fail "Unknown option: $1" ;;
    esac
done
[[ ${1:-} =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { usage >&2; exit 2; }
run_name=$1
shift

script=$(realpath -- "${BASH_SOURCE[0]}")
repo_dir=$(dirname "$(dirname "$script")")
cd "$repo_dir"
run_dir="$repo_dir/experiments/short_inference/$run_name"
checkpoint_dir="$repo_dir/experiments/short_inference/.checkpoints"
job_name="bimart-$run_name"
parallel=${BIMART_MAX_PARALLEL:-}
[[ -z "$parallel" || "$parallel" =~ ^[1-9][0-9]*$ ]] || fail "BIMART_MAX_PARALLEL must be a positive integer."

if ! "$dry_run"; then
    mkdir -p -- "$run_dir/logs"
    exec 9>"$run_dir/submit.lock"
    flock -n 9 || fail "Another launcher is submitting work for $run_name."
    active_jobs=$(squeue --noheader --user="$(id -un)" --name="$job_name" --format='%i')
    [[ -z "$active_jobs" ]] || fail "Run $run_name already has queued or running jobs."
fi

manifest=assets/test_filenames.txt
if [[ -f "$run_dir/windows.txt" ]]; then
    manifest="$run_dir/windows.txt"
fi
mapfile -t windows < "$manifest"
(( ${#windows[@]} > 0 )) || fail "Empty window manifest: $manifest"
declare -A window_indices=()
for index in "${!windows[@]}"; do
    window="${windows[index]}"
    [[ "$window" =~ ^[A-Za-z0-9_]+_s[0-9]+_[0-9]+$ ]] || fail "Invalid window ID: $window"
    [[ -z "${window_indices[$window]:-}" ]] || fail "Duplicate window ID: $window"
    window_indices[$window]=$index
done

selected=("${!windows[@]}")
pairs=(0 1 2 3 4)
if (( $# > 0 )); then
    selected=()
    pairs=(0)
    declare -A selected_indices=()
    for window in "$@"; do
        [[ "$window" =~ ^[A-Za-z0-9_]+_s[0-9]+_[0-9]+$ && -n "${window_indices[$window]:-}" ]] ||
            fail "Unknown pilot window: $window"
        index="${window_indices[$window]}"
        [[ -z "${selected_indices[$index]:-}" ]] || fail "Duplicate pilot window: $window"
        selected_indices[$index]=1
        selected+=("$index")
    done
fi
if [[ -n "$only_pair" ]]; then
    pairs=("$only_pair")
fi

total=0
declare -A arrays=()
for pair in "${pairs[@]}"; do
    pending=()
    for index in "${selected[@]}"; do
        if ! pair_complete "${windows[index]}" "$pair"; then
            pending+=("$index")
        fi
    done
    count="${#pending[@]}"
    (( count > 0 )) || continue
    total=$((total + count))
    if (( count == ${#windows[@]} )); then
        indices="0-$((count - 1))"
    else
        indices=$(IFS=,; printf '%s' "${pending[*]}")
    fi
    arrays[$pair]="$indices${parallel:+%$parallel}"
    printf 'Clips %s and %s: %s jobs\n' "$((2 * pair))" "$((2 * pair + 1))" "$count"
done

printf '%s jobs for %s, one GPU and 20 minutes per job.\n' "$total" "$run_name"
if [[ -n "$parallel" ]]; then
    printf 'Launcher concurrency cap: %s jobs.\n' "$parallel"
else
    printf 'Slurm controls concurrency across all arrays.\n'
fi
if "$dry_run" || (( total == 0 )); then
    exit
fi

if [[ ! -f "$run_dir/windows.txt" ]]; then
    printf '%s\n' "${windows[@]}" > "$run_dir/windows.txt.tmp"
    mv -- "$run_dir/windows.txt.tmp" "$run_dir/windows.txt"
fi
mkdir -p -- "$checkpoint_dir"
stage_checkpoint motion b76212ab8d6fc55f63cb2b2362b9f69a4100dcddb12765169a5e6a8f18026821
stage_checkpoint contact ac012d724b44fa23019be13163640c34f1df14433dc07a6bbb2b21007d1e854b

previous_job=
for pair in "${pairs[@]}"; do
    [[ -n "${arrays[$pair]:-}" ]] || continue
    dependency=()
    if [[ -n "$parallel" && -n "$previous_job" ]]; then
        dependency=(--dependency="afterany:$previous_job")
    fi
    job=$(sbatch --parsable --job-name="$job_name" --chdir="$repo_dir" \
        --array="${arrays[$pair]}" --output="$run_dir/logs/%A_%a.log" "${dependency[@]}" \
        "$script" --worker "$run_dir" "$checkpoint_dir" "$pair")
    previous_job="${job%%;*}"
    [[ "$previous_job" =~ ^[0-9]+$ ]] || fail "Unexpected sbatch response: $job"
    printf 'Submitted array %s for clips %s and %s\n' "$job" "$((2 * pair))" "$((2 * pair + 1))"
done
