# hoi_gen data for BimArt

Converts hoi_gen's MANO motions (`/data/lishiqi/art/hoi_gen/_DATA/hoi_gen_motion_data_mano`) into the data BimArt
trains and runs on, without changing any BimArt code. Everything lives in this folder; outputs go to new folders
under `data/`.

| File | Env | What it does |
| --- | --- | --- |
| `export.py` | `art` | usable clips -> ARCTIC's raw layout (`data/hoigen_raw`), using hoi_gen's URDF loader and MANO model |
| `features.py` | `bimart_env` | BimArt's hand/object features (`data/hoigen_processed_data`), mesh dict, sequence list |
| `stats.py` | `bimart_env` | normalization statistics in BimArt's two `.pkl` formats (hoi_gen, or hoi_gen + ARCTIC train) |
| `arctic_frame.py` | `bimart_env` | ARCTIC re-framed with the same template rule (`data/arctic_processed_data_gravity`) |
| `data.py` | `bimart_env` | BimArt's two datasets, subclassed: hoi_gen file list, mesh dict, windows from the hold span; for re-framed ARCTIC, its mesh dict; hoi_gen + ARCTIC mixed |
| `run_bimart.py` | `bimart_env` | runs BimArt's unmodified training / inference scripts with those datasets |
| `infer_parallel.py` | `bimart_env` | BimArt's inference on ARCTIC's test windows split over GPU worker processes (same outputs, per-window seeds, resumable) |
| `check.py` | `bimart_env` | checks: ARCTIC reproduction, windows, sample formats, mesh dict, contact sanity, template frames |
| `hoigen_utils.py` | both | names, the crop, the window rule, the template rule (`gravity_axes`) |
| `configs/*.yaml` | | BimArt configs that inherit `config_files/*` and point at the hoi_gen data |

## Run

From the BimArt root:

```bash
conda activate art
python preprocess/hoigen/export.py --workers 48             # 13 min on 48 cores; data/hoigen_raw (2 GB)
conda activate bimart_env
python preprocess/hoigen/features.py --workers 48           # 1.5 min; data/hoigen_processed_data (108 GB)
python preprocess/hoigen/stats.py --workers 48              # 1 min; shared translation spread (see below)
python preprocess/hoigen/arctic_frame.py --workers 24       # 2 min; ARCTIC in the same frame (56 GB), checked
python preprocess/hoigen/check.py --arctic box/s01/box_grab_01 laptop/s10/laptop_use_01 \
       --base_dir data/hoigen_processed_data --frames       # all checks should PASS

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
`mano.npy`, 14 MB, plus the 11 `meta/object_vtemplates/<object>/{mesh.obj,parts.json}`, 3 MB) and the frames in
`preprocess/hoigen/arctic_frames.json`,

```bash
python preprocess/hoigen/arctic_frame.py --raw_dir data/arctic_raw --ref_dir "" \
       --frames_json preprocess/hoigen/arctic_frames.json      # 20 s; data/arctic_processed_data_gravity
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
  angle opens the part, opening meaning away from the joint limit the clip starts nearest to; joints without limits
  point to the person's right. Angle 0 is that closed pose.
* the turn about the hinge (`hoigen_utils.gravity_axes`, with the base pose at the clip's first frame): horizontal
  hinges get **y = world up**; vertical hinges, whose z is already up, get **x = toward the person**.

So every object's "up" (and, for vertical hinges, the person's side) is the same template direction, and
`arctic_frame.py` re-frames ARCTIC by the same function (see below). In the data: hoi_gen 926 horizontal / 531
vertical hinges, world up at rest exactly on +y / +z (p90 0 deg; up to 44 deg for the 8 hinges tilted within 15 deg
of the 45 deg split); ARCTIC within 2 deg (phone 7 deg).

Earlier rules, still available: `arctic_random` has the same z conventions but turns each object about its hinge by
a random angle (fixed per object), so that the models would learn every turn. They did not: with one clip per
object they memorised each object at its one turn (2026-12-06: on 110 training clips re-exported at a new turn,
the motion model given GT contact went from 0.7 to 6.6 cm hand error, the contact model's IoU with GT from 0.28 to
0.09), and transferred nothing to ARCTIC. `urdf` is the first rule (z = minus the URDF joint axis, x from the URDF
base frame, whose up axis varies by source: z for 882 clips, y for 534). Both reproduce their old data exactly.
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
* z sign: the 3 vertical hinges (espresso machine, microwave, scissors) already point up. Of the 8 horizontal ones,
  ketchup and phone open with a negative angle (ARCTIC's sequences start closed: ketchup at 2.40 rad, phone at 2.87,
  and the angle falls as they open), so their z flips and their angle is negated.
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

## The 2026-12-06 re-export (gravity frame)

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
