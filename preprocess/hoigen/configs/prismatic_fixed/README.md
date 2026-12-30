# Matched training budgets for the prismatic benchmark

Each setting trains a contact model for 151,200 updates and a motion model for 151,400 updates. Every update has 200 windows. The cosine learning rate schedule includes 100 warmup updates. The initial seed is 0. The runs start from scratch.

| Setting | Eligible windows | Per batch | Feature convention |
| --- | ---: | --- | --- |
| arctic | 119,905 | 200 ARCTIC | Original ARCTIC |
| prismatic | 31,450 | 200 prismatic | Gravity |
| prismatic_mixed | 151,355 | 100 ARCTIC and 100 prismatic | Gravity for both sources |
| hinge_mixed | 412,453 | 100 ARCTIC and 100 hinge | Original ARCTIC for both sources |

The [prismatic split](../../splits/prismatic_objects.json) has 157 training objects and 50 test windows, one per held-out object. The earlier 58-window evaluation used the same training objects. Both mixed settings use the full ARCTIC training split, including grab and use. The object frames differ between the prismatic mixture and the ARCTIC baseline.

## Sampling and reporting

With `max_train_steps` enabled, `num_epochs` denotes equally sized reporting blocks. The 200 blocks contain 756 contact or 757 motion updates apiece. Both schedulers use the length of this loader times the block count. The per-source iterator consumes each shuffled pool before reshuffling and carries any remaining indices into the next batch and reporting block. The split between sources is determined by the indices of the underlying files, even after the dataset shuffles its window list. Training configurations without a step budget keep the standard loaders.

Every 30,000 updates the trainer writes `model_step_<step>.pth`, through step 150,000. Motion checkpoints use EMA weights. The final result is `experiments/<kind>_model_<setting>_fixed/model_final.pth`. The driver checks the six checkpoints for finite parameters, scheduler counts and motion EMA counts before writing `verified.json` beside the final checkpoint. The early checkpoints are for evaluation.

## Running

From the repository root in `bimart_env`, prepare the balanced statistics and check all eight configurations. Each mixture needs two sets of training statistics from [the preprocessing pipeline](../../README.md).

| Source | Natural mixture | HOI-Gen alone |
| --- | --- | --- |
| prismatic | `data/prismatic_split/mixed` | `data/prismatic_split/hoigen` |
| hinge | `data/hoigen_arctic_mixed_original` | `data/hoigen_processed_data_arctic_original` |

```bash
python -m preprocess.hoigen.prismatic_balanced_stats
python -m preprocess.hoigen.prismatic_balanced_stats --source hinge
python -m preprocess.hoigen.configs.prismatic_fixed.check
```

The script weights the natural mixture by the total window count divided by twice the ARCTIC count. The remaining weight goes to HOI-Gen alone. This gives each source 50% and accounts for differences in source means when computing the shared translation standard deviation.

Submit a separate job for each setting and model kind (`contact` or `motion`). For example, from the repo root on a Slurm cluster with H200 GPUs:

```bash
sbatch --gres=gpu:H200:1 --cpus-per-task=16 --mem=144G --time=24:00:00 \
  preprocess/hoigen/configs/prismatic_fixed/train.sbatch prismatic_mixed motion
```

Adjust memory for the setting. The hinge mixture used 192 GiB for contact and 208 GiB for motion. Only `prismatic_mixed` needs at least 65 GiB free in Slurm's `TMPDIR`. Its driver applies `preprocess/hoigen/arctic_frames.json`, verifies the conversion, and releases the temporary directory on exit. Use the checked-in YAML and driver to reproduce that job because the saved runtime config points at the temporary feature directory.
