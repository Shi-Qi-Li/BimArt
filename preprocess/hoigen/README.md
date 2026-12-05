# hoi_gen data for BimArt

Converts hoi_gen's MANO motions (`/data/lishiqi/art/hoi_gen/_DATA/hoi_gen_motion_data_mano`) into the data BimArt
trains and runs on, without changing any BimArt code. Everything lives in this folder; outputs go to new folders
under `data/`.

| File | Env | What it does |
| --- | --- | --- |
| `export.py` | `art` | usable clips -> ARCTIC's raw layout (`data/hoigen_raw`), using hoi_gen's URDF loader and MANO model |
| `features.py` | `bimart_env` | BimArt's hand/object features (`data/hoigen_processed_data`), mesh dict, sequence list |
| `stats.py` | `bimart_env` | normalization statistics in BimArt's two `.pkl` formats |
| `data.py` | `bimart_env` | BimArt's two datasets, subclassed: hoi_gen file list, mesh dict, windows from the hold span |
| `run_bimart.py` | `bimart_env` | runs BimArt's unmodified training scripts with those datasets |
| `check.py` | `bimart_env` | checks: ARCTIC reproduction, windows, sample formats, mesh dict, contact sanity |
| `hoigen_utils.py` | both | names, the crop, the window rule |
| `configs/*.yaml` | | BimArt configs that inherit `config_files/*` and point at the hoi_gen data |

## Run

From the BimArt root:

```bash
conda activate art
python preprocess/hoigen/export.py --workers 48             # 13 min on 48 cores; data/hoigen_raw (2 GB)
conda activate bimart_env
python preprocess/hoigen/features.py --workers 48           # 1.5 min; data/hoigen_processed_data (108 GB)
python preprocess/hoigen/stats.py --workers 48              # 1 min; shared translation spread (see below)
python preprocess/hoigen/check.py --arctic box/s01/box_grab_01 laptop/s10/laptop_use_01 \
       --base_dir data/hoigen_processed_data                # all checks should PASS

# train BimArt's two models (GPU) with its own scripts:
python preprocess/hoigen/run_bimart.py train_motion  --yaml_file preprocess/hoigen/configs/train_motion_hoigen.yaml
python preprocess/hoigen/run_bimart.py train_contact --yaml_file preprocess/hoigen/configs/train_contact_hoigen.yaml
```

The models land in `experiments/motion_model_hoigen` and `experiments/contact_model_hoigen`, next to BimArt's own.
All hoi_gen sequences are training data; evaluate on ARCTIC's test set with BimArt's own scripts, run directly:

```bash
python inference/bimart_inference.py --config_file preprocess/hoigen/configs/bimart_inference_hoigen_on_arctic.yaml
python quant_eval/bimart_metrics.py --experiment_dir experiments/motion_model_hoigen/ --npy_dir eval_output/test_inference
```

That config is BimArt's `config_files/bimart_inference.yaml` (ARCTIC test windows, mesh dict, guidance) with three
changes: the hoi_gen-trained motion model, its stats (`data.stat_dict_path`), and the hoi_gen-trained contact
model with its stats (`contact_inference_hoigen_on_arctic.yaml`). Each model is always run with the stats it was
trained with; BimArt's ARCTIC-trained models keep `assets/*_norm_stats.pkl`.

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

**Template orientation** (`--template_frame`, `export.template_frame`). BimArt's models read the object's shape and
contacts in the template frame, so the way an object sits in it must look the same in hoi_gen as in ARCTIC.
ARCTIC's templates (measured on its 11 objects at rest) follow three conventions, which the default
`arctic_random` borrows, using hoi_gen's world (up, the person's side) and each clip's own motion:
* vertical hinges (within 45 deg of up) point up (ARCTIC: 3 of 3);
* other hinges are signed so that a positive angle opens the part (ARCTIC: 7 of 8), opening meaning away from the
  joint limit the clip starts nearest to; joints without limits point to the person's right;
* angle 0 is that closed pose (the template shows the object closed).

The fourth degree of freedom, how the object is turned about its hinge, ARCTIC fixes differently for each object
(up is -y for its laptop, +x for its mixer, +y for its notebook, ...). So `arctic_random` turns each hoi_gen object by
a random angle about the hinge (fixed per object), and the models learn every turn; gravity stays known through
the global rotation input. `urdf` is the earlier rule (z = minus the URDF joint axis, x from the URDF base frame,
whose up axis varies by source: z for 882 clips, y for 534); it reproduces the first converted data exactly.
Neither changes the angle's role: BimArt only uses it to pose the template, never as a model input.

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
```

Names: `<key>` is the hoi_gen folder with every non-alphanumeric run replaced by `-` (BimArt takes the category
from the first `_` token of a sequence name); `<sequence>` = `<key>_<motion name>`; `<source>` plays ARCTIC's
subject. Both feature files also hold `hand_state` and `frame_offset` (hoi_gen frame number of saved frame 0);
BimArt ignores extra keys.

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
