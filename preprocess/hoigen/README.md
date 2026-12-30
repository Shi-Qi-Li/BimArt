# hoi_gen data for BimArt

Converts hoi_gen's MANO motions (`/data/lishiqi/art/hoi_gen/_DATA/hoi_gen_motion_data_mano`) into the data BimArt
trains and runs on, without changing any BimArt code. Everything lives in this folder; outputs go to new folders
under `data/`.

| File | Env | What it does |
| --- | --- | --- |
| `export.py` | `art` | usable clips -> ARCTIC's raw layout (`data/hoigen_raw`), using hoi_gen's URDF loader and MANO model; `--joint_type prismatic`: the slider clips (`data/hoigen_raw_prismatic`) |
| `features.py` | `bimart_env` | BimArt's hand/object features (`data/hoigen_processed_data`), mesh dict, sequence list; slider clips with a slider posing (`data/hoigen_processed_prismatic`) |
| `stats.py` | `bimart_env` | normalization statistics in BimArt's two `.pkl` formats (hoi_gen, or hoi_gen + ARCTIC train) |
| `arctic_frame.py` | `bimart_env` | ARCTIC re-framed with the same template rule (`data/arctic_processed_data_gravity`) |
| `data.py` | `bimart_env` | BimArt's two datasets, subclassed: hoi_gen file list, mesh dict, windows from the hold span; for re-framed ARCTIC, its mesh dict; hoi_gen + ARCTIC mixed |
| `run_bimart.py` | `bimart_env` | runs BimArt's unmodified training / inference scripts with those datasets |
| `infer_parallel.py` | `bimart_env` | BimArt's inference on ARCTIC's test windows split over GPU worker processes (same outputs, per-window seeds, resumable) |
| `object_split.py` | either | train / test split of the hoi_gen clips by object (`splits/objects.json`): new families + new instances, leakage rules, chosen test windows |
| `prismatic_split.py` | `art` | train / test split of hoi_gen's slider clips (one moving prismatic joint) by object (`splits/prismatic_objects.json`), compatible with the hinge split, for the cross-joint-type study |
| `check.py` | `bimart_env` | checks: ARCTIC reproduction, windows, sample formats, mesh dict, contact sanity, template frames |
| `hoigen_utils.py` | both | names, the crop, the window rule, the template rules (`opening_sign`, `gravity_axes`, `arctic_counterpart`) |
| `arctic_frames.json` | | ARCTIC's 11 objects under the gravity rule (`arctic_frame.py --frames_only`); `arctic_frames_before_20261211.json` is the version with ketchup and phone flipped by mistake, needed to evaluate models trained before 2026-12-11 |
| `configs/*.yaml` | | BimArt configs that inherit `config_files/*` and point at the hoi_gen data |

## Run

From the BimArt root:

```bash
conda activate art
python preprocess/hoigen/export.py --workers 48             # 11-13 min on 48 cores; data/hoigen_raw (2 GB)
conda activate bimart_env
python preprocess/hoigen/features.py --workers 48           # 1.5 min; data/hoigen_processed_data (108 GB)
python preprocess/hoigen/stats.py --workers 48              # 1 min; shared translation spread (see below)
python preprocess/hoigen/arctic_frame.py --workers 24       # 2 min; ARCTIC in the same frame (56 GB), checked
python preprocess/hoigen/check.py --arctic box/s01/box_grab_01 laptop/s10/laptop_use_01 \
       --base_dir data/hoigen_processed_data --frames --opening   # all checks should PASS

# train BimArt's two models (GPU) with its own scripts:
python preprocess/hoigen/run_bimart.py train_motion  --yaml_file preprocess/hoigen/configs/train_motion_hoigen.yaml
python preprocess/hoigen/run_bimart.py train_contact --yaml_file preprocess/hoigen/configs/train_contact_hoigen.yaml
```

The models land in `experiments/<exp_name>` next to BimArt's own (set `exp_name` in a config that inherits these).
All hoi_gen sequences are training data; evaluate on ARCTIC's test set **in the same template frame** (models
trained on gravity-frame data, the default since 2026-12-06):

```bash
python preprocess/hoigen/run_bimart.py infer_arctic \
       --config_file preprocess/hoigen/configs/bimart_inference_hoigen_on_arctic_gravity.yaml
python quant_eval/bimart_metrics.py --experiment_dir experiments/motion_model_hoigen_gravity/ --npy_dir eval_output/test_inference
```

That config is BimArt's `config_files/bimart_inference.yaml` (ARCTIC test windows, guidance) with these changes:
the hoi_gen-trained motion model and its stats (`data.stat_dict_path`), the hoi_gen-trained contact model with its
stats (`contact_inference_hoigen_on_arctic_gravity.yaml`), and the re-framed ARCTIC data (`data.base_dir:
data/arctic_processed_data_gravity`). `run_bimart.py infer_arctic` makes BimArt read that folder's mesh dict instead
of `assets/`'s. BimArt's own split picks the same 278 test windows, and the outputs (object and hands in the world)
are identical to the original frame's (checked: 2e-8 m object, 1.2e-7 m hands on a ketchup window), so the metrics
are directly comparable. Each model is always run with the stats it was trained with; BimArt's ARCTIC-trained models
keep `assets/*_norm_stats.pkl` and ARCTIC's own frame (`bimart_inference_hoigen_on_arctic.yaml` /
BimArt's configs, run directly). To fine-tune on ARCTIC in the gravity frame, use `run_bimart.py
train_motion_arctic` / `train_contact_arctic` with a config whose base dir is `data/arctic_processed_data_gravity`.

## HOI-Gen only in ARCTIC's original template frames

Train on the same 1,457 HOI-Gen clips (292,548 windows) used by `mixed_arctic_original`, with normalization
computed over HOI-Gen's training windows. Evaluate on BimArt's original ARCTIC test split.

```bash
python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_data_arctic_original --workers 24
python preprocess/hoigen/run_bimart.py train_motion --yaml_file preprocess/hoigen/configs/train_motion_hoigen_arctic_original.yaml
python preprocess/hoigen/run_bimart.py train_contact --yaml_file preprocess/hoigen/configs/train_contact_hoigen_arctic_original.yaml
python inference/bimart_inference.py --config_file preprocess/hoigen/configs/bimart_inference_hoigen_on_arctic_original.yaml
```

## hoi_gen + ARCTIC (mixed training)

Both datasets in the gravity frame, concatenated with the natural mix: every hoi_gen training window (292,548) and
every window of ARCTIC's 257 training sequences by BimArt's own split and window rule (119,905), once each
(`data.MixedMotionDataset` / `MixedContactData`: each part is built by its own class, the parts' sequences, windows
and mesh dicts are then concatenated). ARCTIC's test sequences stay out, so its 278 test windows remain a test set.

```bash
python preprocess/hoigen/stats.py --workers 48 --arctic_dir data/arctic_processed_data_gravity \
       --out_dir data/hoigen_arctic_mixed                    # 2 min; stats over all 412,453 mixed windows
python preprocess/hoigen/check.py --mixed preprocess/hoigen/configs/train_contact_mixed.yaml \
       preprocess/hoigen/configs/train_motion_mixed.yaml     # 3.5 min; all checks should PASS
python preprocess/hoigen/run_bimart.py train_contact_mixed --yaml_file preprocess/hoigen/configs/train_contact_mixed.yaml
python preprocess/hoigen/run_bimart.py train_motion_mixed  --yaml_file preprocess/hoigen/configs/train_motion_mixed.yaml
python preprocess/hoigen/run_bimart.py infer_arctic --config_file preprocess/hoigen/configs/bimart_inference_mixed_on_arctic.yaml
```

Inference with both mixed models on ARCTIC's test set, split over 16 workers (4 per H100; ~1.4x the throughput of
one process per GPU; each worker runs BimArt's unmodified inference script on every 16th window):

```bash
python preprocess/hoigen/infer_parallel.py --config_file experiments/motion_model_mixed/inference_arctic.yaml \
       --gpus 0 1 2 3 --procs_per_gpu 4
python quant_eval/bimart_metrics.py --experiment_dir experiments/motion_model_mixed/ --npy_dir eval_output/test_inference
```

Outputs are named and placed exactly as by one sequential run (`<filename>_batch<b>_run0_kp.npy`, b = the window's
line in `assets/test_filenames.txt`); each window is seeded with b, and finished windows are skipped on a rerun.
The 2026-12-08 run (1 sample, 16 workers on 4 H100s, 6.8 h): Pen 1.57, Contact 99.06, Art 83.56, Accel 0.159
(`experiments/motion_model_mixed/metrics/evaluation.json`).

For the multimodality metric (APD over 10 samples per window), `configs/bimart_inference_mixed_on_arctic_10samples.yaml`
writes 10 samples per window to `eval_output/test_inference_10samples`; score it with `bimart_metrics.py
--npy_dir eval_output/test_inference_10samples --run_multimodality`. About 10x the 1-sample cost (~6.4 GPU-minutes
per sample on an H100). On another machine it needs, besides this repo and BimArt's assets/MANO:
`data/hoigen_arctic_mixed/*_norm_stats.pkl`, the two model folders `experiments/motion_model_mixed/` and
`experiments/contact_model_mixed/` (at least `model_final.pth`), and ARCTIC's test set in the gravity frame. Build
the latter there instead of copying it (8.4 GB): from ARCTIC's raw data for the 44 test sequences (`object.npy` and
`mano.npy`, 14 MB, plus the 11 `meta/object_vtemplates/<object>/{mesh.obj,parts.json}`, 3 MB) and the frames these
models were trained with, `preprocess/hoigen/arctic_frames_before_20261211.json`,

```bash
python preprocess/hoigen/arctic_frame.py --raw_dir data/arctic_raw --ref_dir "" \
       --frames_json preprocess/hoigen/arctic_frames_before_20261211.json   # 20 s; data/arctic_processed_data_gravity
```

writes the 44 test sequences and the mesh dict; BimArt's split picks the same 278 windows. Tested 2026-12-09 from a
17 MB copy of just those raw files: all 88 feature files and the mesh dict bit-identical to the ones the mixed
models were evaluated on.

The configs are BimArt's training configs plus the two data folders (`base_dir` for hoi_gen, `arctic_base_dir` for
ARCTIC; under `data:` in the motion config) and the mixed stats. The mixed stats (2026-12-06) differ from hoi_gen's
mainly in the object translation: per-axis std 34 / 33 / 46 mm, shared 38.2 mm (hoi_gen alone: 18.1 mm).
`check.py --mixed` checks, for both models: the window counts of each part against its own rule, every window's
sequence and object, three windows of each part equal to the same window built from its own data alone, equal
formats across the parts, and DataLoader batches.

## Compare generated motion against ground truth

Run from the repo root in `bimart_env`. Give the exporter the two folders containing your saved `*_kp.npy` files.

```bash
python scripts/compare_motion.py \
  --arctic experiments/motion_model_arctic_use/eval_output/test_inference_10samples \
  --mixed experiments/motion_model_mixed_use/eval_output/test_inference_10samples \
  --window microwave_use_04_s09_356 \
  --out out/motion_comparison/arctic_use
```

Each window gets a self-contained HTML file. Download that file and open it in a browser with WebGL 2. To browse several windows, copy the output folder and open `index.html`. The three views share a camera and timeline, and the two models have independent run selectors. The viewer uses 30 fps source timing and exports every second frame by default. Use `--stride 1` for every frame.

Pass several IDs after `--window`, or use `--all` for the windows present in both folders. Matching uses the window ID, so batch indices can differ. Use results from the same test data and coordinate frame. The exporter checks the saved object trajectory and ground-truth hands before sharing them across panels. Run numbers identify the samples saved by each inference job.

Export runs on CPU using your saved inference files and MANO assets. For a large export, run the same command in a CPU Slurm job. The browser reads the HTML locally, so viewing needs no SSH port forwarding or server.

### Single-page comparison

Use `--single-page` to put every selected window in one self-contained `index.html`. This example includes ground truth and the three fixed-budget models with all 64 frames and ten runs per window.

```bash
python scripts/compare_motion.py \
  --arctic experiments/motion_model_arctic_fixed/eval_output/test_prismatic_10samples \
  --mixed experiments/motion_model_prismatic_mixed_fixed/eval_output/test_prismatic_10samples \
  --mixed-label "ARCTIC + Prismatic (50/50)" \
  --prismatic experiments/motion_model_prismatic_fixed/eval_output/test_prismatic_10samples \
  --all --single-page --stride 1 \
  --out out/motion_comparison/prismatic_fixed_10samples
```

Open the file in a WebGL 2 browser. Scroll to a row and use **Play** or drag its timeline. Drag any view to orbit all four panels in the row. Use **+** and **−** or Shift + scroll to zoom. The **All windows** selector sets one matching run across the page. Each model also has its own selector. The viewer retains these choices and the camera position when you scroll away.

## Held-out objects (`folds.py`, the "unseen objects" setting)

BimArt's split tests every object (and mostly the same people) it trained on. Here a fold removes every sequence of
some ARCTIC objects from training (both models and the stats) and tests only on those objects' official test
sequences: the same 4 per object, so the same windows as BimArt's own test, and a model trained with the objects seen
is the upper bound on exactly these windows. The three folds hold out one shape family each, from the objects'
geometry alone (`folds.py make` measures it; no result went into the rule):

| Fold | Rule | Held out | ARCTIC train windows | Test windows |
|---|---|---|---|---|
| A | level hinge, moving part about the fixed part's size (area ratio >= 0.75) and the fixed part flat (thinnest / longest <= 0.15): two flat halves | laptop, notebook, phone, waffleiron | 73,503 | 108 |
| B | level hinge otherwise: a lid, cap or head on a bulky body | box, capsulemachine, mixer, ketchup | 76,809 | 101 |
| C | vertical hinge at rest | microwave, espressomachine, scissors | 89,498 | 69 |

Measured: A size 0.82-1.07, flatness <= 0.11; B size <= 0.65, flatness >= 0.24 (hinge from `arctic_frames.json`,
size and flatness from `meta/object_vtemplates/<object>/{top,bottom}.obj`). Over the three folds every object is
held out once and the tests together are BimArt's 278 windows.

Three arms per fold, and one reference run (`configs/folds/`, written by `folds.py configs`; batch size 200 for all):

* `arctic`: ARCTIC's training sequences of the other objects only;
* `mixed`: plus every hoi_gen sequence (natural mix);
* `mixed_minus`: plus hoi_gen without the held-out objects' kinds (`folds.NEAR`, by hoi_gen catalog type or family:
  A drops 311 objects (laptops, binders, contact grills, flip phones, smartphones), B 186 (the boxes family,
  bottles, stand mixers, coffee machines), C 145 (scissors, snips, microwaves, coffee machines)). It asks whether
  hoi_gen helps beyond having objects like the test objects;
* `seen_arctic` (reference, trained once): ARCTIC alone with every object in training (BimArt's own split), same
  frame, batch and stats recipe; tested on all 278 windows, from which each fold's report takes its objects. It is
  the upper bound: what the arms would get with the objects seen.

A config's `fold` (a `folds/<F>.json`; top level in contact configs, under `data:` in motion configs) and
`fold_exclude_near` are applied by `run_bimart.py` in every mode (`data.set_fold`): the ARCTIC datasets keep the
other objects' training sequences for training and the held-out objects' test sequences for testing, the hoi_gen
datasets drop the near kinds. Stats come from each run's own training windows only; the ARCTIC-only runs use
BimArt's per-dimension recipe (no `--contact_translation_from`, whose numbers were computed with every object in).
Each run has five configs: `train_contact_*`, `train_motion_*`, `contact_inference_*`, `bimart_inference_*` (1
sample per window) and `bimart_inference_*_10samples` (for APD).

`folds_run.py` prints every step's commands (`--run` runs them; a training starts in the background with its log in
`experiments/<exp>/train.log`, and refuses when the model exists or the stats or data are missing):

```bash
python preprocess/hoigen/folds.py make      # folds/{A,B,C}.json (+ the measurement table)
python preprocess/hoigen/folds.py configs   # configs/folds/*.yaml (50)
python preprocess/hoigen/folds.py check     # through data.py's classes: no held-out object in training, tests =
                                            # 4 official sequences per held-out object, no near kind in mixed_minus
python preprocess/hoigen/folds_run.py data              # the gravity-frame rebuild (print only: two conda envs)
python preprocess/hoigen/folds_run.py plan --fold C     # everything for fold C and the reference, in order:
python preprocess/hoigen/folds_run.py stats --fold C --run                          # + --fold seen, once
python preprocess/hoigen/folds_run.py train --fold C --arm arctic --model contact --gpu 3 --run   # one at a time
python preprocess/hoigen/folds_run.py eval_contact --fold C --gpu 0 --run           # contact models alone, minutes
python preprocess/hoigen/folds_run.py train --fold C --arm arctic --model motion --gpu 3 --run
python preprocess/hoigen/folds_run.py infer --fold C --arm arctic --samples 10 --gpus 0 1 2 3 --run
python preprocess/hoigen/folds_run.py eval --fold C --samples 10 --run              # per-window BimArt metrics
python preprocess/hoigen/folds_run.py report --fold C --samples 10 --run            # or --fold all: the 278 windows
```

Evaluation scripts:

* `eval_contact.py --config <bimart_inference config>`: the contact model alone on that config's test windows
  (the pipeline's own windows and inputs, N samples, seeded 0..N-1): IoU of predicted and real contact regions
  (mean and best sample), contact-centre error, spread of the samples' centres (cm). Checked: BimArt's released
  contact model on the 278 windows gives IoU 0.136, best 0.209, centre 7.43 cm, spread 4.21 cm (earlier scripts:
  0.137, 0.212, 7.4, 4.19; different noise per window). One GPU, under a minute.
* `eval_windows.py <npy dir>`: BimArt's five metrics per window (Pen, Contact, Art, Accel from run 0; APD from all
  runs) plus each hand's contact with the moving part and the distance to the real hands. On the 278 windows of
  `experiments/motion_model_mixed`: Contact 99.058 and Accel 0.1592 as BimArt's evaluation.json, Pen 1.5737 vs 1.5681
  (one frame) and Art 83.584 vs 83.559 (three frames), within pysdf's own noise (BimArt's metric classes run twice on
  the same files differ by one and four frames). 30 s on 32 cores.
* `folds_report.py --fold C|all`: the arms and the reference on their common windows (matched by window name),
  per fold and per object, differences to `arctic` with a paired bootstrap over windows, and "gap closed" =
  (run - arctic) / (seen - arctic). Writes `experiments/folds_report/fold<F>_<n>sample(s).{md,json}`.

Under a fold, inference sees only the held-out windows, so `batch<b>` in the output names (and the seed b) counts
windows within the fold's test set: the arms of one fold get the same names and seeds, while the reference (all 278
windows) is matched by window name (`<sequence>_<subject>_<start>`), which the evaluation scripts do.

Needs the gravity-frame data built after the 2026-12-11 opening fix (`data/hoigen_processed_data`,
`data/arctic_processed_data_gravity`; the earlier ones were deleted 2026-12-11). The hoi_gen raw export
(`data/hoigen_raw`) was redone on 2026-12-12; the features and ARCTIC's re-framing are still to be built.
`folds.py check` was run on the original-frame folders (same files, sequences and windows): passed, with the counts
in the table above.

## ARCTIC "use" sequences only (`configs/use_only/`)

ARCTIC labels every sequence by name: `<object>_grab_NN` (the object is carried, the joint stays still: angle range
median 2.4 deg) or `<object>_use_NN` (the joint is turned: 126 deg). Every hoi_gen clip turns a joint, so it counts as
"use". This pair compares ARCTIC alone with hoi_gen + ARCTIC on "use" data only, in ARCTIC's original frame and
BimArt's own split:

| Arm | Training | Test | Stats (`data/use_only/`) |
|---|---|---|---|
| `arctic_use` | ARCTIC's 208 "use" training sequences (of 257): 96,400 windows | 31 "use" test sequences (of 44): 201 of the 278 windows | `arctic`: per dimension (BimArt's recipe) |
| `mixed_use` | the same + all 1,457 hoi_gen clips (`hoigen_processed_data_arctic_original`): 292,548 + 96,400 windows | the same 201 windows | `mixed`: shared translation std |

Both use batch size 200 and BimArt's other training settings. The filter is the config key `arctic_kinds: [use]`
(top level in contact configs, under `data` in motion configs; read by `data.set_fold`, so every `run_bimart.py`
mode, `infer_parallel.py` and `eval_contact.py` apply it), and `stats.py --arctic_kinds use`. Without the key nothing
changes. Inference must go through `run_bimart.py infer_arctic`: BimArt's script run directly would test all 278 windows.

```bash
# stats (CPU, 20 s and 1 min; already in data/use_only/)
python preprocess/hoigen/stats.py --base_dir "" --arctic_dir data/arctic_processed_data \
       --no-shared_translation_std --arctic_kinds use --out_dir data/use_only/arctic --workers 48
python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_data_arctic_original \
       --arctic_dir data/arctic_processed_data --arctic_kinds use --out_dir data/use_only/mixed --workers 48

# train (GPU)
python preprocess/hoigen/run_bimart.py train_contact_arctic --yaml_file preprocess/hoigen/configs/use_only/train_contact_arctic_use.yaml
python preprocess/hoigen/run_bimart.py train_motion_arctic  --yaml_file preprocess/hoigen/configs/use_only/train_motion_arctic_use.yaml
python preprocess/hoigen/run_bimart.py train_contact_mixed  --yaml_file preprocess/hoigen/configs/use_only/train_contact_mixed_use.yaml
python preprocess/hoigen/run_bimart.py train_motion_mixed   --yaml_file preprocess/hoigen/configs/use_only/train_motion_mixed_use.yaml

# test on the 201 "use" windows (1 sample; the *_10samples configs for APD, with infer_parallel.py)
python preprocess/hoigen/run_bimart.py infer_arctic --config_file preprocess/hoigen/configs/use_only/bimart_inference_arctic_use.yaml
python preprocess/hoigen/run_bimart.py infer_arctic --config_file preprocess/hoigen/configs/use_only/bimart_inference_mixed_use.yaml
python quant_eval/bimart_metrics.py --experiment_dir experiments/motion_model_arctic_use/ --npy_dir eval_output/test_inference
python quant_eval/bimart_metrics.py --experiment_dir experiments/motion_model_mixed_use/  --npy_dir eval_output/test_inference
```

On the 201 windows, the real hands score Pen 1.10 %, Contact 98.2 %, Art 87.1 %, Accel 0.173 (over all 278: 1.04,
95.8, 78.4, 0.178). Checked: every config's ARCTIC file lists equal `stats.py`'s, and the inference test set is
exactly the "use" windows of the 278, in the same order. Under the filter, `batch<b>` in the output names (and the
seed b) counts windows within the 201, the same for both arms.

### Use-only pairs on held-out folds A and B

The Fold A and B configs use the tracked manifests [A.json](folds/A.json) and [B.json](folds/B.json). Each
`arctic_use` arm trains on the other folds' ARCTIC use sequences. Each `mixed_use` arm adds all 1,457 HOI-Gen
clips (292,548 windows) in ARCTIC's original template frames. Both arms of a fold test on its official ARCTIC
use windows in the same order.

| Fold | Held-out objects | ARCTIC training sequences / windows | Mixed training windows | Test windows |
|---|---|---:|---:|---:|
| A | laptop, notebook, phone, waffleiron | 127 / 57,779 | 350,327 | 79 (22 / 27 / 17 / 13) |
| B | box, ketchup, mixer, capsulemachine | 133 / 62,133 | 354,681 | 73 (24 / 11 / 19 / 19) |

The original-frame HOI-Gen export includes 249 clips aligned with Fold A's laptop or phone templates
(44,032 windows) and 77 clips aligned with Fold B's box, ketchup, or mixer templates (14,690 windows).

```bash
fold_use_configs=preprocess/hoigen/configs/use_only
for fold_letter in A B; do
    python preprocess/hoigen/stats.py --base_dir "" --arctic_dir data/arctic_processed_data \
        --no-shared_translation_std --arctic_kinds use --fold "preprocess/hoigen/folds/${fold_letter}.json" \
        --out_dir "data/use_only/fold${fold_letter}_arctic" --workers 16
    python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_data_arctic_original \
        --arctic_dir data/arctic_processed_data --arctic_kinds use --fold "preprocess/hoigen/folds/${fold_letter}.json" \
        --out_dir "data/use_only/fold${fold_letter}_mixed" --workers 48
    for use_arm in arctic mixed; do
        use_experiment="fold${fold_letter}_${use_arm}_use"
        python preprocess/hoigen/run_bimart.py "train_contact_${use_arm}" --yaml_file "$fold_use_configs/train_contact_${use_experiment}.yaml"
        python preprocess/hoigen/run_bimart.py "train_motion_${use_arm}" --yaml_file "$fold_use_configs/train_motion_${use_experiment}.yaml"
        python preprocess/hoigen/infer_parallel.py --config_file "$fold_use_configs/bimart_inference_${use_experiment}_10samples.yaml"
        python preprocess/hoigen/eval_windows.py "experiments/motion_model_${use_experiment}/eval_output/test_inference_10samples" \
            --out "experiments/motion_model_${use_experiment}/metrics/windows_evaluation_10samples.json"
    done
done
```

### The same pair on unseen objects (held-out fold C)

`*_foldC_arctic_use.yaml` and `*_foldC_mixed_use.yaml` add `fold: preprocess/hoigen/folds/C.json` to the pair above
(same frame, split, batch size and stats recipes):

| Arm | Training | Test | Stats (`data/use_only/`) |
|---|---|---|---|
| `foldC_arctic_use` | the "use" training sequences of folds A + B (8 objects): 156 sequences, 72,888 windows | the "use" official test sequences of fold C (espresso machine, microwave, scissors): 9 sequences, 49 windows (15 / 17 / 17) | `foldC_arctic` |
| `foldC_mixed_use` | the same + all 1,457 hoi_gen clips: 292,548 + 72,888 windows | the same 49 windows | `foldC_mixed` |

```bash
python preprocess/hoigen/stats.py --base_dir "" --arctic_dir data/arctic_processed_data --no-shared_translation_std \
       --arctic_kinds use --fold preprocess/hoigen/folds/C.json --out_dir data/use_only/foldC_arctic --workers 48
python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_data_arctic_original --arctic_dir data/arctic_processed_data \
       --arctic_kinds use --fold preprocess/hoigen/folds/C.json --out_dir data/use_only/foldC_mixed --workers 48
python preprocess/hoigen/run_bimart.py train_contact_arctic --yaml_file preprocess/hoigen/configs/use_only/train_contact_foldC_arctic_use.yaml
python preprocess/hoigen/run_bimart.py train_motion_arctic  --yaml_file preprocess/hoigen/configs/use_only/train_motion_foldC_arctic_use.yaml
python preprocess/hoigen/run_bimart.py train_contact_mixed  --yaml_file preprocess/hoigen/configs/use_only/train_contact_foldC_mixed_use.yaml
python preprocess/hoigen/run_bimart.py train_motion_mixed   --yaml_file preprocess/hoigen/configs/use_only/train_motion_foldC_mixed_use.yaml
python preprocess/hoigen/run_bimart.py infer_arctic --config_file preprocess/hoigen/configs/use_only/bimart_inference_foldC_arctic_use.yaml
python preprocess/hoigen/run_bimart.py infer_arctic --config_file preprocess/hoigen/configs/use_only/bimart_inference_foldC_mixed_use.yaml
```

Checked as above: no held-out object in training, the test is exactly fold C's "use" windows of the 278, in order.
Caveat of the original frame: export.py turned the hoi_gen clips with an ARCTIC counterpart to ARCTIC's template
(`arctic_original`, match_turn), so 9 microwave and 58 scissors clips (14,521 windows, 5 % of hoi_gen's) carry the
held-out objects' template turn; the ARCTIC-only arm has no such clips. The espresso machine has no counterpart. The
other 1,064 clips without a counterpart have a random turn.

### Fold C use-only mixed without HOI-Gen coffee machines

`foldC_mixed_use_no_coffee` removes the six coffee-machine assets listed in `folds/C_coffee_machines.json` from
both training stages. These include three portafilter twists, one filter-holder swing, and two steam-wand pivots.
The remaining training set has 1,451 HOI-Gen clips (291,453 windows) and the original 156 ARCTIC sequences
(72,888 windows). The test set is the same 49 windows, including 15 espresso-machine windows. Use the ablation's
own normalization stats in both training and inference. The configs inherit the mixed arm's training settings.

```bash
cfg=preprocess/hoigen/configs/use_only
python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_data_arctic_original \
       --arctic_dir data/arctic_processed_data --arctic_kinds use \
       --fold preprocess/hoigen/folds/C_coffee_machines.json --fold_exclude_near \
       --out_dir data/use_only/foldC_mixed_no_coffee --workers 48
python preprocess/hoigen/run_bimart.py train_contact_mixed --yaml_file "$cfg/train_contact_foldC_mixed_use_no_coffee.yaml"
python preprocess/hoigen/run_bimart.py train_motion_mixed --yaml_file "$cfg/train_motion_foldC_mixed_use_no_coffee.yaml"
python preprocess/hoigen/infer_parallel.py --config_file "$cfg/bimart_inference_foldC_mixed_use_no_coffee_10samples.yaml"
python quant_eval/bimart_metrics.py --experiment_dir experiments/motion_model_foldC_mixed_use_no_coffee \
       --npy_dir eval_output/test_inference_10samples --category espressomachine \
       --run_multimodality --prefix evaluation_espresso_10samples
```

### Fold C use-only mixed without four HOI-Gen coffee machines

`foldC_mixed_use_minus_coffee4` excludes the three Articraft portafilter clips and the AOC automatic espresso
machine `001` steam-wand clip. The AOC automatic espresso machine `002` and AOC coffee machine `002` remain in
training. The four exclusions in `folds/C_coffee_machines_4.json` remove 720 windows, leaving 1,453 HOI-Gen clips
(291,828 windows) and 72,888 ARCTIC training windows. This arm inherits the mixed run's training settings and
uses the same 49 ARCTIC test windows.

```bash
foldc_use_configs=preprocess/hoigen/configs/use_only
python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_data_arctic_original \
       --arctic_dir data/arctic_processed_data --arctic_kinds use \
       --fold preprocess/hoigen/folds/C_coffee_machines_4.json --fold_exclude_near \
       --out_dir data/use_only/foldC_mixed_minus_coffee4 --workers 48
python preprocess/hoigen/run_bimart.py train_contact_mixed --yaml_file "$foldc_use_configs/train_contact_foldC_mixed_use_minus_coffee4.yaml"
python preprocess/hoigen/run_bimart.py train_motion_mixed --yaml_file "$foldc_use_configs/train_motion_foldC_mixed_use_minus_coffee4.yaml"
python preprocess/hoigen/infer_parallel.py --config_file "$foldc_use_configs/bimart_inference_foldC_mixed_use_minus_coffee4_10samples.yaml"
python preprocess/hoigen/eval_windows.py \
       experiments/motion_model_foldC_mixed_use_minus_coffee4/eval_output/test_inference_10samples \
       --out experiments/motion_model_foldC_mixed_use_minus_coffee4/metrics/windows_evaluation_10samples.json
```

### Fold C use-only mixed without similar HOI-Gen objects

`foldC_mixed_minus_use` applies the full `folds/C.json` exclusion list to the use-only mixed run. It removes
145 HOI-Gen clips (6 coffee machines, 19 microwaves, 113 scissors, and 7 snips) and 31,452 windows. The training
set has 1,312 HOI-Gen clips (261,096 windows) and 156 ARCTIC sequences (72,888 windows). The test set uses the same
49 ARCTIC windows as `foldC_mixed_use`.

```bash
foldc_use_configs=preprocess/hoigen/configs/use_only
python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_data_arctic_original \
       --arctic_dir data/arctic_processed_data --arctic_kinds use \
       --fold preprocess/hoigen/folds/C.json --fold_exclude_near \
       --out_dir data/use_only/foldC_mixed_minus --workers 48
python preprocess/hoigen/run_bimart.py train_contact_mixed --yaml_file "$foldc_use_configs/train_contact_foldC_mixed_minus_use.yaml"
python preprocess/hoigen/run_bimart.py train_motion_mixed --yaml_file "$foldc_use_configs/train_motion_foldC_mixed_minus_use.yaml"
python preprocess/hoigen/infer_parallel.py --config_file "$foldc_use_configs/bimart_inference_foldC_mixed_minus_use_10samples.yaml"
python preprocess/hoigen/eval_windows.py \
       experiments/motion_model_foldC_mixed_minus_use/eval_output/test_inference_10samples \
       --out experiments/motion_model_foldC_mixed_minus_use/metrics/windows_evaluation_10samples.json
```

## hoi_gen object split (`object_split.py`, `configs/object_split/`)

Tests BimArt on hoi_gen objects it has never seen, in two ways: (1) the ARCTIC-only model directly; (2) a model
trained on the split's training objects. `splits/objects.json` (made 2026-12-18 from the gravity export
`data/hoigen_raw`, 1,457 clips, one per object):

| Set | Objects | Test windows | Types | What |
| --- | ---: | ---: | ---: | --- |
| train | 1,273 | | 101 | everything else |
| `new_family` | 110 | 220 (2 per object) | 26 | 9 whole catalog families: decor, cameras, wrenches, eyewear, time_and_globes, optics, mechanical_hand_tools, security, audio |
| `new_instance` | 74 | 74 (1 per object) | 39 | whole generator groups of types that stay in training (36 objects of ARCTIC-like types) |

Leakage rules (`make` builds them in, `check` verifies the file):
* a generator group (catalog source + source_label, e.g. the 169 aoc laptops from one prompt) never straddles train
  and test, nor do near-identical shapes of two groups (mean symmetric Chamfer < 1% of the bbox diagonal; one pair);
* no type or family of `new_family` has an object in train or `new_instance`, and none is ARCTIC-like (`folds.NEAR`):
  new to both models. Three generator groups span two families (articraft remote: remote controls + input devices;
  fidget_toy: + desk toys and a pen; faucet_with_side_handle: + a lab device), so `make` refuses a family set that
  would split them;
* the gravity frame frames each object from its own shape, using no ARCTIC object (the original-frame export turns
  some clips to ARCTIC's templates: do not test on it);
* stats for a model trained on the split come from its training objects only (`stats.py --hoigen_split`);
* no validation split: there is no checkpoint choice (BimArt trains a fixed schedule).

Audit (in the file, per test object): the nearest training shape is never within 1% (`new_family` median 4.8%, never
the same type; `new_instance` 3.4%). Test windows: per test object, the non-overlapping 64-frame windows (BimArt's
test windows) where the joint turns most; 279 of the 294 turn >= 10 deg. Report per type, then over types, with
bootstrap over objects (windows of one object are not independent).

The loaders take the split from the config key `hoigen_split` (top level in contact configs, under data in motion
configs; data.py): train and test sequences from the file instead of `<base_dir>/split.json`, and in the test the
file's chosen windows only. `run_bimart.py infer_hoigen` runs BimArt's inference on them (`infer_parallel.py --mode
infer_hoigen` sharded). Needs the gravity features (`features.py` -> `data/hoigen_processed_data`); for (1), the
ARCTIC-only gravity model of the folds' reference (`configs/folds/*seen_arctic*`, which needs
`data/arctic_processed_data_gravity`). About 6.7 min per window and sample on an H100 (mostly the refinement).

```bash
python preprocess/hoigen/object_split.py check --base_dir data/hoigen_processed_data
# (2) train on the training objects, test on the test objects
python preprocess/hoigen/stats.py --hoigen_split preprocess/hoigen/splits/objects.json --out_dir data/object_split/hoigen --workers 48
cfg=preprocess/hoigen/configs/object_split
python preprocess/hoigen/run_bimart.py train_contact --yaml_file $cfg/train_contact_hoigen_split.yaml
python preprocess/hoigen/run_bimart.py train_motion  --yaml_file $cfg/train_motion_hoigen_split.yaml
python preprocess/hoigen/infer_parallel.py --mode infer_hoigen --config_file $cfg/bimart_inference_hoigen_split.yaml --gpus 0 1 2 3
# (1) the ARCTIC-only model (gravity frame, trained by configs/folds/train_*_seen_arctic.yaml) on the same windows
python preprocess/hoigen/infer_parallel.py --mode infer_hoigen --config_file $cfg/bimart_inference_arctic_on_hoigen_split.yaml --gpus 0 1 2 3
# per-window metrics (rows carry the object key; join with splits/objects.json test_objects for set / type / family)
python preprocess/hoigen/eval_windows.py experiments/motion_model_hoigen_split/eval_output/test_hoigen_split \
       --hoigen_raw_dir data/hoigen_raw --object_split preprocess/hoigen/splits/objects.json \
       --out experiments/motion_model_hoigen_split/metrics/windows_test_hoigen_split.json --workers 32
```

HOI-Gen geometry scoring uses Open3D 0.18.0. Install it in the evaluation environment if needed
(`python -m pip install open3d==0.18.0`). Pass the raw export used to generate the prediction inputs
(`data/hoigen_raw_arctic_original` for the ARCTIC-original-frame runs). The evaluator checks the exported
template against the saved object poses. The aggregate `quant_eval/bimart_metrics.py` accepts the same
`--hoigen_raw_dir` option.

Contact and articulation count frames with a hand vertex less than 5 mm from the original triangles, for the
whole object on moving frames and for the moving part on articulating frames. Penetration counts frames with a
vertex more than 1 cm inside an object component. Watertight, non-self-intersecting components use signed
distance. For other components, the scorer uses distance to the actual triangles and estimates the interior
with 16 fixed pairs of opposite rays. A pair votes for the interior if both rays cross an odd number of faces.
A vertex needs a majority of pairs to support it. A component narrower than 2 cm along an axis cannot contain
a point this deep within its bounds.

`Penetration_1cm` includes all frames. Large holes and self-intersections can make the estimated interior
ambiguous. The report gives `Penetration_1cm_confirmed_all` for crossings into validated closed components
and `Penetration_1cm_estimated_only` for the additional frames detected through the open-mesh estimate.
Both percentages use all frames as their denominator.

`*_10samples.yaml` variants: 10 samples per window (APD). Another family set: `object_split.py make --families
a,b,... --out splits/<name>.json`, then point `hoigen_split` at it.

## Slider split (`prismatic_split.py`, cross joint type)

For testing hinge-trained models (ARCTIC, hoi_gen's revolute clips) on sliders, against models that also trained on
sliders. The checked-in `splits/prismatic_objects.json` keeps 157 training objects and 50 test windows.
Eight of the original 58 test objects were removed from evaluation and remain outside training.
The 50 windows include 15 from `hinge_split`, 19 from `held_out_group` and 16 from `held_out_type`.
See the [fixed-budget training guide](configs/prismatic_fixed/README.md) for the four training settings.

### Original 58-window split

The following table and audit describe the full split generated on 2026-12-20.

Clips: of the 309 clips whose only moving joint is prismatic, 215 slide: one rigid slider (as `export.py`'s hinge
check; 3 fail: another link moves), travel >= 2 cm (about two template-point spacings at 4,000 points), and a
non-overlapping 64-frame test window moving >= 1 cm. The other 91 are presses (pump bottles, sprays, pot lids lifted
a few mm, buttons, clicks).

| Set | Objects | Test windows | Types | What |
| --- | ---: | ---: | ---: | --- |
| train | 157 | | 36 | syringe 39, utility knife 12, zipper 10, stovetop kettle 10, storage box 9, juicer 8, ... |
| test, `hinge_split` | 18 | 18 | 6 | sliders of the hinge split's held-out families / test generator groups: adjustable wrench 9, hand pump 4, specialty tool 2, jewelry box, easel, eyeglasses |
| test, `held_out_group` | 23 | 23 | 9 | whole generator groups, half of a slider type that stays in training: utility knife 8, caliper 5, printer/scanner 2, clamp 2, remote 2, toaster, stapler, vise, zipper |
| test, `held_out_type` | 17 | 17 | 4 | whole slider types training has not seen: contact grill 6, suitcase 5, hole punch 4, bicycle part 2 |

Rules (`make` builds them in, `check` recomputes the clips and verifies the file): generator groups (merged by
near-identical shape, Chamfer < 1% of the bbox diagonal after a principal-axes alignment; no merge was needed) never
straddle train and test; no training slider belongs to a held-out family or a test generator group of
`splits/objects.json`, so a model trained on both splits' train sets has seen neither test set; types with held-out
groups keep at least one group and half their objects in training. Test windows: 58, one per object, the non-overlapping
window where the slider moves most (1.6-17.6 cm, median 5.1 cm; `--win 2` gives 116); starts are saved-frame numbers under `hoigen_utils.crop_range`.

Audit (per test object in the file): nearest training slider >= 1.45% Chamfer (median 3.2%), nearest hinge object
>= 1.38% (median 2.9%); 53 of 58 test objects are of a type that has hinge clips, 21 of a generator group with hinge
training clips (`type_hinge_clips`, `group_hinge_clips`), 23 of a type with training sliders (`type_in_train`);
7 are ARCTIC-like (contact grill, jewelry box). Report the test set whole and by `held_out_by`.

```bash
conda activate art
# Reproduce and check the full split separately to preserve the 50-window benchmark.
python preprocess/hoigen/prismatic_split.py make --out data/prismatic_full.json
python preprocess/hoigen/prismatic_split.py check --split data/prismatic_full.json
```

## Slider clips (`export.py --joint_type prismatic`)

```bash
conda activate art
python preprocess/hoigen/export.py --joint_type prismatic --workers 32   # 5 min; data/hoigen_raw_prismatic (215 clips)
conda activate bimart_env
python preprocess/hoigen/features.py --raw_dir data/hoigen_raw_prismatic --workers 24   # 30 s; data/hoigen_processed_prismatic (16 GB)
python preprocess/hoigen/check.py --base_dir data/hoigen_processed_prismatic --max_seqs 0
python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_prismatic \
       --hoigen_split preprocess/hoigen/splits/prismatic_objects.json --out_dir data/prismatic_split/hoigen --workers 24
# For balanced training, also compute the natural mixture with gravity-aligned ARCTIC features.
python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_prismatic \
       --hoigen_split preprocess/hoigen/splits/prismatic_objects.json --arctic_dir data/arctic_processed_data_gravity \
       --out_dir data/prismatic_split/mixed --workers 24
python -m unittest preprocess.hoigen.tests.test_slider
```

The same raw layout and files as the hinge export, written to `data/hoigen_raw_prismatic` so that nothing mixes
slider clips into hinge training by accident. Exactly the 215 clips of `prismatic_split.py` (the travel thresholds
live in `hoigen_utils`: `SLIDE_MIN_TRAVEL`, `SLIDE_MIN_WINDOW_TRAVEL`); skipped: 91 presses, 3 not one rigid slider
(`skipped.jsonl`). Log of the 2026-12-21 run: `data/hoigen_logs/export_prismatic_20261221.log`.

* State: ARCTIC's 7 numbers per frame, but `state[0]` is the slider's displacement in metres (not an angle): the
  template's top part moves by `state[0]` along the template z axis (`export.bimart_pose(..., slider=True)`), the
  bottom part stays, then the whole object takes the rotation and translation (mm) as for hinges.
  `template.npz` has `joint_type = "prismatic"` (hinge templates have no `joint_type`).
* Template frame (`export.slider_frame`, the hinge conventions carried over): origin at the joint's frame with the
  slider closed; vertical slides z up (4 of 50 open downwards: `state[0] <= 0`), other slides z the way the part
  opens, read from the shape (`hoigen_utils.slide_opening_sign`), so `state[0] >= 0`; no closed side (13 clips, e.g.
  zippers): z to the person's right, else toward the person. `state[0] = 0` is the joint limit on the closed side,
  or, where that limit is less closed than positions the clip reaches (URDF limits past the body: a caliper jaw
  40 cm off its beam, a pump rod through the base; 16 clips), the most closed position between the two. Gravity rule
  for the turn about z (horizontal: y = world up; vertical: x = toward the person).
* The closed side is a shape guess: decisive for most clips (|open margin| >= 0.1 for 172, < 0.1 for 30, none for
  13; `template_frame.open_margin` in `clips.jsonl`), but it can come out reversed for a jaw that slides along a beam
  past the fixed jaw (seen on `aoc-caliper-005`: its `state[0] = 0` is the open jaw).
* Checked: the export's own check (template + state vs the stored link poses, <= 2.7e-7 m); against hoi_gen's
  forward kinematics of the URDF, part by part at 5 frames per clip, <= 0.28 mm, which is the template sampling's own
  distance to the mesh (hinge templates: 0.23 mm); the 46-clip hinge sample re-exported with this code is identical
  to `data/hoigen_raw` (files and `clips.jsonl` rows), so hinge exports are unchanged.
* Features (`features.py`, 2026-12-21): BimArt's feature code with its object posing replaced, for templates with
  `joint_type = "prismatic"`, by `hoigen_utils.slide_verts_to_world_batch` (the top part moves by `state[0]` along z;
  identical to BimArt's posing when `state[0] = 0`). The unit-sphere copy (mesh dict entry, BPS features) is scaled
  so the farthest vertex is at 0.85 over the clip's whole travel, rest pose included, and the slide is scaled with
  it (`state[0] * scale`): a slide, unlike a turn about the origin, changes distances from it, and a rest-pose scale
  would have put 78 of the 215 objects past 0.85 when slid (up to radius 1.6, outside the BPS points). The entry
  carries `joint_type` and `slide_range` (m). Hinge features are unchanged (24 clips recomputed: every array
  identical to `data/hoigen_processed_data_arctic_original`). Checked per clip: pose vs the export <= 1.3e-7 m,
  MANO <= 1.2e-7 m, unit copy = metre template x scale (<= 2e-8 m) and within radius 0.85, potpourri3d's heat solver;
  `check.py` passes on all 215. The windows are the hinge ones: 43,237 train, 811 test; under
  `splits/prismatic_objects.json` the loaders (config key `hoigen_split`) give 157 training sequences (31,450
  windows) and the 50 chosen test windows. Stats from those training windows: `data/prismatic_split/hoigen`
  (shared translation std 19.0 mm; hoi_gen hinges 18.1 mm).
* Inference and guidance use the mesh dictionary's `joint_type` to pose sliders with displacement in metres after
  undoing the unit-sphere scale. `configs/prismatic_split/bimart_inference_*.yaml` run one sample on each of the
  50 held-out windows. Score the predictions with `eval_windows.py --hoigen_raw_dir data/hoigen_raw_prismatic
  --object_split preprocess/hoigen/splits/prismatic_objects.json`. The original-triangle scoring uses a 0.1 mm
  change in displacement between frames for slider articulation and reports metrics by `held_out_by`.

## Which clips

hoi_gen objects are URDFs with any number of joints; BimArt's object is ARCTIC's: a two-part template whose top part
turns about the template's z axis, posed by 7 numbers per frame `[angle, axis-angle rotation, translation in mm]`.
Only clips where exactly one joint moves (qpos range > 1e-3) and that joint is revolute or continuous fit that
exactly. `export.py` also checks that the links really move as one hinge: the child turns about the joint axis by
qpos, and every link stays fixed to the base or to the child within 1e-3 (the same bar that defines a moving joint,
so a key or button pressed by less than 1 mm counts as static and is posed where it starts; `rigid_err` in
`clips.jsonl` says by how much it moved). Mimic joints driven by the moving joint fail this and are skipped. The
template and states must rebuild the object at every kept frame (to 1e-4 m; in practice ~1e-7 m).
`data/hoigen_raw/skipped.jsonl` lists every rejected clip and why.

## How a clip is converted

**Object frame and state.** The template frame has its origin on the hinge and its z axis along the hinge
(BimArt turns the top part about the template's z axis). Part 0 (top) is the moving joint's child and everything
below it; part 1 (bottom) is every other link. The global rotation and translation are the base link's world pose
composed with the template frame. The base may move (lifted objects). Metres.

**Template orientation** (`--template_frame`, `export.template_frame`). BimArt's models read the object's shape,
contacts and hands in the template frame, so an object must sit in it the same way in hoi_gen as in ARCTIC. The
default rule, `gravity`, fixes all three rotational degrees of freedom from the hinge and the world at rest:
* z along the hinge. Vertical hinges (within 45 deg of up) point up; other hinges are signed so that a positive
  angle opens the part, and angle 0 is the closed side, as for all 11 ARCTIC objects. **Which side is closed is read
  from the shape** (`hoigen_utils.opening_sign`): the side on which the moving and the fixed part lie closer together
  (mean inverse distance over pairs of surface points), compared at the angles the clip visits, widened by 20 deg.
  Parts with no closed side (wheels, knobs, screw caps: under 2% difference) point to the person's right.
* the turn about the hinge (`hoigen_utils.gravity_axes`, with the base pose at the clip's first frame): horizontal
  hinges get **y = world up**; vertical hinges, whose z is already up, get **x = toward the person**.

So every object's "up" (and, for vertical hinges, the person's side) is the same template direction, and
`arctic_frame.py` re-frames ARCTIC by the same function (see below). In the data: hoi_gen 926 horizontal / 531
vertical hinges, world up at rest exactly on +y / +z (p90 0 deg; up to 44 deg for the 8 hinges tilted within 15 deg
of the 45 deg split); ARCTIC within 2 deg (phone 7 deg).

**Bug fixed on 2026-12-11.** Until then "closed" was the joint limit nearest to the pose the clip *starts* in. A clip
that starts open got its z reversed, and with "up" fixed that turns the object by 180 deg about up: 131 of the 197
laptops with a clear base side lay on the other side of the hinge from ARCTIC's laptop, and the positive angle opened
only 47 of the 93 flat-hinge clips whose name says open or close. Now 194 of 195 laptops lie on ARCTIC's side, and 85
of the 93 open with a positive angle (3 of the other 8 move both ways, so their name does not settle it). It affected
every rule but `urdf`, so all data and models from before that date. `check.py --opening` re-measures it on the stored
templates, and rejects data exported before the fix. Known limits: some URDFs let a door swing into the body
(microwaves); there the parts are closest at the impossible end. Those hinges are vertical, so only the pose at angle
0 is wrong, not the direction, and `arctic_original` corrects it for microwaves.

`arctic_original` is for training together with ARCTIC in ARCTIC's own frame. ARCTIC turns each object about its hinge
differently (world up at rest lies at -49 deg from x for the box, +100 for the notebook, ...), so no rule
reproduces it. A clip whose object type and moving part ARCTIC also has (`hoigen_utils.arctic_counterpart`: 393
clips, of which 238 laptops, 75 boxes, 58 scissors, 11 phones, 9 microwaves) gets the turn that lines its closed
shape up with ARCTIC's (`export.match_turn`); the others get a random turn. Comparing shapes instead of "up" matters
for the phone (ARCTIC's rests open and face down) and for scissors (no fixed side toward the person).

Earlier rules, still available: `arctic_random` has the same z conventions but turns each object about its hinge by
a random angle (fixed per object), so that the models would learn every turn. They did not: with one clip per
object they memorised each object at its one turn (2026-12-06: on 110 training clips re-exported at a new turn,
the motion model given GT contact went from 0.7 to 6.6 cm hand error, the contact model's IoU with GT from 0.28 to
0.09), and transferred nothing to ARCTIC. `urdf` is the first rule (z = minus the URDF joint axis, x from the URDF
base frame, whose up axis varies by source: z for 882 clips, y for 534). `urdf` reproduces its old data exactly.
No rule changes the world: object and hands in the world are identical under every rule (checked on all 1,457
clips: original meshes posed 8.6e-8 m, MANO bit-identical). The template's 4,000 surface samples are drawn in the
template frame, so for 22% of objects a different rule gives a different, equally even sampling of the same surface
(float rounding in the area-weighted draw). BimArt uses the angle only to pose the template, never as a model input.

**World frame.** BimArt reads the object's world rotation and translation, so training data must share the world
frame of the test data. ARCTIC's world is z up with the subject facing -y (the SMPL-X body axes in its raw_seqs);
hoi_gen's is y up with the person facing +z. `export.py` therefore turns hoi_gen's world +90 deg about x (y -> z,
z -> -y) before anything else: object base and link poses, and the MANO root rotation and translation (MANO turns
about its root joint J0, so `t' = A (J0 + t) - J0`). Everything in the object's frame (template, hand keypoints,
direction vectors, contacts) is unchanged by it. `--world hoigen` keeps hoi_gen's frame.

**Object geometry.** `hoi_gen.assets.urdf.load_object`, i.e. collision meshes, else visual: the surface hoi_gen
generated the hands against. hoi_gen meshes range from a few primitives to ~160k vertices, while BimArt measures
everything at template vertices (ARCTIC's have 2.2k-4k). So the template's vertices are N = 4000 points sampled
evenly over the surface (area-weighted pool, then farthest-point sampling; at least 512 per part, BimArt's basis
points per part), and its faces are a mesh on exactly those points (`export.sample_mesh`: geodesic nearest-point
labels on a finely subdivided copy, then the dual triangles). Strips narrower than the point spacing (frames, rims,
strings) get no faces that way, so when a part's mesh covers its surface poorly, a second mesh from Euclidean
nearest points that face the same way is built and the better-covering one kept (`labels` in `clips.jsonl`).
`template_mesh` in `clips.jsonl` reports per part how far the original surface lies from the mesh. BimArt's BPS
features, contact distances, guidance, refinement and metrics therefore all use a ~4k-vertex template like
ARCTIC's. The features use only the points, so the mesh matters for inference and metrics, not for training.
`template.npz` also keeps the original mesh (`mesh_*`) in the template frame.

**Hands.** hoi_gen's MANO parameters (betas 0, axis-angle), in the output world frame. The hand pose is made relative to MANO's
mean pose, because BimArt's layer has `flat_hand_mean=False` and hoi_gen stores the absolute pose. `fitting_err` is
hoi_gen's SMPL-X -> MANO paired-vertex error in metres.

**Frames.** Every clip is 360 frames at 30 fps, like ARCTIC. The saved frames run from 10 frames before the first
frame where a hand is attached (`hand_state == 2`) to 10 frames after the last one, plus one frame before that
span: BimArt reads the frame before each window as the translation reference, so windows start at saved frame 1.
The approach from rest and the return to rest are dropped; everything in between is kept, including mid-clip
re-grips and stretches where no hand holds, because windows must be contiguous.

**Windows** (`data.py`, `hoigen_utils.split_windows`). 64 frames, as BimArt. A window is dropped when more than
half of its frames have no hand attached (`data.max_no_hand_frac` in the motion config). Train: every remaining
start (BimArt slides by one frame). Test, if a test set is made: non-overlapping remaining windows.
`base_frame` / `end_frame` are not used.

**No split.** Every sequence is training data: `split.json` lists all of them under `train` and none under
`test`. To hold some objects out later, run `features.py --test_frac 0.1` (per source, by object; existing
features are reused, only `split.json` changes) and recompute `stats.py`.

**Normalization stats** (`stats.py`). BimArt's recipe: a mean and a standard deviation per input dimension, over
every frame of every training window; the models are trained and tested with these (never ARCTIC's or test-set
stats: the contact module reads both its own file and the motion model's). One change, on by default
(`--no-shared_translation_std` turns it off): the three global-state dimensions holding the object's translation
since the frame before the window share one std, the root of the mean of their three variances (18.1 mm; 17.7 mm
in the contact file, whose translation is measured from the window's first frame). hoi_gen objects almost never
move sideways (per-axis std 1.4 / 14 / 28 mm on x / y / z), so a per-axis std would turn the sideways motion of
ARCTIC's test objects into inputs ~150 training stds away; shared, they stay at ~10-16. It uses training data only
and changes no other number. `norm_stats_info.json` records the choice and the per-axis values. Changing it means
retraining: a model must be tested with the stats it was trained with.

## ARCTIC in the same frame (`arctic_frame.py`)

ARCTIC's templates also turn the top part about z through the origin, so re-framing ARCTIC is one rotation per
object (`arctic_frames.json` has every number):
* z sign: nothing flips. The 3 vertical hinges (espresso machine, microwave, scissors) already point up, and the 8
  horizontal ones already open with a positive angle: ARCTIC's angle 0 is every object's closed pose. (Until
  2026-12-11 ketchup and phone were flipped by mistake, because their sequences start open, at 2.40 and 2.87 rad.
  `data/arctic_processed_data_gravity` built before then has the flip; rebuild it with `--force` before training on
  re-exported gravity data, and keep or rebuild the old one, with `--frames_json
  preprocess/hoigen/arctic_frames_before_20261211.json`, for models trained on it.) ARCTIC's phone rests face down, so
  with y = world up it lies turned by 180 deg from a phone resting face up; `arctic_original` has no such difference.
* turn about z: `gravity_axes` with world up (+z) and the person's side (+y; object -> pelvis is +y in every
  object's sequences) at each sequence's first frame, averaged per object. Up varies by at most 6 deg across an
  object's sequences; the person's side by up to 25 / 57 / 78 deg for the espresso machine / microwave / scissors,
  which ARCTIC places at varying turns.
* new template coordinates `v' = M v`; per frame angle `sigma * angle`, rotation `Rg M^T`, translation, MANO,
  points, faces, parts and scale unchanged.

It writes all 301 sequences (so BimArt's own split picks the same 44 test sequences and 278 windows) with
`features.features()`, plus the re-framed mesh dict, into `data/arctic_processed_data_gravity`. BimArt's
`data/arctic_processed_data` and `assets/` are untouched. Checks on every sequence against BimArt's own ARCTIC
features: posed object in the world 4e-8 m, contact distances 2.4e-7 m, object-frame hands equal to ARCTIC's turned
by M 2.4e-7 m, world hands 2.4e-7 m, same keys. Under hoi_gen's gravity-frame stats, ARCTIC's test rotation input is
closer to the training range than before (99th percentile |z| 3.9 / 2.4 / 2.4, was 4.5 / 4.8 / 2.4).

## Outputs

```
data/hoigen_raw/                                ARCTIC's raw layout
  raw_seqs/<source>/<sequence>.object.npy       [T, 7] float32: angle, axis-angle, translation (mm)
  raw_seqs/<source>/<sequence>.mano.npy         ARCTIC's mano dict (left/right: rot, pose, trans, shape, fitting_err)
  raw_seqs/<source>/<sequence>.hand_state.npy   [T, 2] hoi_gen codes (0 free, 1 approaching, 2 attached, 3 releasing)
  raw_seqs/<source>/<sequence>.check.npz        independent reconstruction at 3 frames, for features.py's checks
  meta/object_vtemplates/<key>/template.npz     verts, faces, parts (template frame, metres) + original mesh_*
  meta/object_vtemplates/<key>/info.json        hinge, axes, source URDF, mesh quality, the clip row
  clips.jsonl, skipped.jsonl
data/hoigen_processed_data/                     what BimArt's loaders read
  <key>/<source>/<sequence>_processed_hand_features.npy   keys of preprocess/hand_feature_preprocess.py
  <key>/<source>/<sequence>_processed_obj_features.npy    keys of preprocess/obj_feature_preprocess.py
  mesh_dict_unit_sphere_085_no_recenter.npy               like assets/ (verts scaled to radius 0.85, not re-centred)
  split.json, features_report.jsonl
  motion_norm_stats.pkl, contact_norm_stats.pkl           (stats.py; BimArt's format)
  norm_stats_info.json                                    how they were computed (shared translation spread or not)
data/arctic_processed_data_gravity/             ARCTIC in the gravity frame (arctic_frame.py), BimArt's layout
  <category>/<subject>/<sequence>_processed_{hand,obj}_features.npy
  mesh_dict_unit_sphere_085_no_recenter.npy, arctic_frames.json, features_report.jsonl
```

Names: `<key>` is the hoi_gen folder with every non-alphanumeric run replaced by `-` (BimArt takes the category
from the first `_` token of a sequence name); `<sequence>` = `<key>_<motion name>`; `<source>` plays ARCTIC's
subject. Both feature files also hold `hand_state` and `frame_offset` (hoi_gen frame number of saved frame 0);
BimArt ignores extra keys.

## The 2026-12-12 re-export (gravity frame, after the opening-direction fix)

The previous gravity export (2026-12-06, opening direction from the clip's start) was renamed, not deleted, to
`data/hoigen_raw_gravity_before_20261211`. The new one is in `data/hoigen_raw` (log
`data/hoigen_logs/export_gravity_20261212.log`, 11 min on 48 workers):

```bash
python preprocess/hoigen/export.py --workers 48 --template_frame gravity --out data/hoigen_raw   # art
python preprocess/hoigen/check.py --opening --raw_dir data/hoigen_raw                           # bimart_env
```

* Same 1,457 clips (same 317 skips) and 292,548 windows; object pose 2.45e-7 m.
* `check.py --opening` passes: a positive angle opens 99.2% of the 769 flat-hinge clips with a closed side (99.0% of
  those that start open), and every angle counts from the closed side. The old export fails it.
* Against the old export: `mano.npy` and `hand_state.npy` byte-identical in all 1,457 clips; the posed object in the
  world equal to 2.4e-7 m (1,363 clips with the same surface samples; 94 resampled by float rounding, old vs new
  points within twice the sample spacing).
* Side of the hinge the base lies on, vs ARCTIC's object under the same rule: laptops 68 -> 193 of 198 with a clear
  side (40 more have the hinge near mid-base); boxes 75 of 75 (unchanged); phones now all 11 on one side, 180 deg
  from ARCTIC's phone, which rests face down (see "ARCTIC in the same frame").
* Not rebuilt yet: `data/hoigen_processed_data` (`features.py`), its stats, `data/arctic_processed_data_gravity`
  (`arctic_frame.py --force`) and the mixed stats `data/hoigen_arctic_mixed` (still from the 2026-12-06 frames).
* Text2HOI's `preprocess/hoigen/convert_hoigen.py` reads `data/hoigen_raw`, so its next run uses this export.

## The 2026-12-11 re-export (ARCTIC's original frame, after the opening-direction fix)

```bash
python preprocess/hoigen/export.py --workers 48 --template_frame arctic_original --out data/hoigen_raw_arctic_original   # art
python preprocess/hoigen/features.py --workers 48 --raw_dir data/hoigen_raw_arctic_original --out data/hoigen_processed_data_arctic_original
python preprocess/hoigen/stats.py --workers 48 --base_dir data/hoigen_processed_data_arctic_original \
       --arctic_dir data/arctic_processed_data --out_dir data/hoigen_arctic_mixed_original
python preprocess/hoigen/check.py --opening --raw_dir data/hoigen_raw_arctic_original --base_dir data/hoigen_processed_data_arctic_original
python preprocess/hoigen/check.py --mixed preprocess/hoigen/configs/train_contact_mixed_arctic_original.yaml ""
```

Same 1,457 clips and 292,548 windows as before the fix, the same motion in the world (7.5e-8 m, MANO files
byte-identical); 885 clips byte-identical, 572 in a new frame (141 laptops, 57 scissors, 11 phones, 9 microwaves, the
ketchup, the mixer, 352 objects ARCTIC does not have). Feature checks: object pose 1.5e-7 m, MANO 2.4e-7 m; all checks
pass. The gravity export was redone on 2026-12-12 (above).

## The 2026-12-06 re-export (gravity frame; made before the 2026-12-11 fix)

Its raw export is kept as `data/hoigen_raw_gravity_before_20261211`; its processed data was deleted on 2026-12-11
(stats in `data/hoigen_logs/old_stats_gravity/`).

Same 1,457 clips and skips as below; 292,548 windows. All checks pass (object pose 1.4e-7 m, MANO 2.4e-7 m;
`check.py --base_dir ... --frames`). Normalization stats: only the three rotation dimensions changed (translation
and scale identical). The arctic_random data was deleted on 2026-12-08 (rebuild with `export.py --template_frame
arctic_random`); its stats are kept in `data/hoigen_logs/old_stats_arctic_random/`.

## The 2026-12-01 run

* 4,325 motions; 1,774 with exactly one moving joint; **1,457 exported** (aoc 782, articraft 415, artiverse 225,
  physag3d 35; 1,239 revolute, 218 continuous). Skipped: 309 prismatic, 7 mimic (not one hinge), 1 without a static
  part. 35 clips have a secondary key/button moving by 0.1-1 mm (`rigid_err`).
* Saved frames per clip: median 275 (p10 234, p90 298). All 1,457 sequences are training data: 292,548 windows
  (ARCTIC's 257 training sequences give 119,905).
* Template meshes (original surface to sample mesh, per object, worse part): mean 0.22 mm median, p99 1.9 mm median
  (0.32 point spacings). 21 objects have p99 above 2 spacings, 5 above 5 (laptop lids built from nested thin frames,
  one microwave): their faces leave gaps, which affects inference and metrics on those objects only.
* Checks: all clips pass (object pose 1.4e-7 m, MANO 1.2e-7 m, heat solver OK); `check.py` passes on ARCTIC and on
  200 sampled sequences. Attached hands: nearest surface sample p50 0.8 mm, p99 2.7 mm.
* World frame: ARCTIC's (all clips `"world": "arctic"`).
* ARCTIC's 278 test windows normalized with these stats (99th percentile of |z|; with ARCTIC's own stats in
  brackets): object shape 2.6 (2.4), contacts 5.9 (4.5), hand action 7.5 (4.2), object rotation 2.9 / 2.3 / 2.6
  (2.8 / 2.4 / 2.0), object translation since the window start 12.3 / 10.7 / 15.6 (3.5 / 3.3 / 3.9; with a per-axis
  std it would be 157 / 14 / 10). That translation is the gap no normalization closes: in 81% of hoi_gen's
  training windows the object moves under 1 cm (std 1.4 / 14 / 28 mm, x / y / z; lifts are along z), while
  ARCTIC's test objects move 51 / 48 / 75 mm (only 27% of its "use" and 0% of its "grab" windows stay under 1 cm).
  Objects are 31-749 mm from the hinge (ARCTIC: 103-361 mm).

## Compatibility checks (`check.py`)

* `features.py`'s feature code, run on ARCTIC raw data, reproduces `data/arctic_processed_data` (same keys, shapes
  and dtypes; floats within 1.3e-7, BimArt ran MANO on the GPU; BPS indices identical; one nearest-vertex tie in
  146,400 direction vectors picks the other, equally near vertex).
* For every clip, `features.py` compares BimArt's own posing (`object_verts_to_world`) and MANO layer against the
  exporter's independent reconstruction from hoi_gen's link poses and MANO model (pilot: 4e-8 m, 1.2e-7 m), and
  checks that potpourri3d's heat solver (used by inference) accepts the posed template.
* World frame (8-clip test against the same clips exported in hoi_gen's frame): object-frame features unchanged
  (1.6e-7; 2 of 433,400 direction vectors pick the other of two equally near vertices), world poses exactly the old
  ones turned by the rotation, and BimArt's MANO layer on the rotated parameters matches the rotated hoi_gen hands.
* The datasets' samples have the keys, shapes and dtypes of ARCTIC samples built by BimArt's own code; every window
  obeys the crop and the no-hand rule; attached hands are within ~1 mm of the sampled surface.
* End to end on an 8-clip pilot (with 2 objects held out): `run_bimart.py` trained both models (1 epoch), BimArt's
  inference ran on a held-out window (contact prior, guided diffusion, MANO fit, refinement, HTML), and
  `quant_eval/bimart_metrics.py` scored it; on hoi_gen's own hands it reports 0% penetration and 100% contact.
