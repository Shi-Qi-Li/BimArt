'''
Held-out object folds on ARCTIC, the "unseen objects" setting. A fold removes every sequence of some ARCTIC objects
from training (motion model, contact model and normalization stats) and is tested only on those objects' official
test sequences (BimArt's split: per object the first and the last three sequences, the same windows as BimArt's own
test). The three folds hold out one shape family each, decided from the objects' geometry alone:

  1. hinge direction with the object at rest (arctic_frames.json, measured by arctic_frame.py): vertical -> C;
  2. level hinges, from the two part meshes: size = the moving part's surface area / the fixed part's, flatness =
     the fixed part's thinnest / longest extent (principal axes). size >= SIZE_MIN and flatness <= FLAT_MAX -> A,
     two flat halves folding onto each other; otherwise B, a lid, cap or head on a bulky body.

  A: laptop, notebook, phone, waffleiron    B: box, capsulemachine, mixer, ketchup    C: microwave, espressomachine,
  scissors (size 0.82-1.07 vs <= 0.65 and flatness <= 0.11 vs >= 0.24: both measures separate A and B cleanly).

Each fold also lists the hoi_gen objects of the held-out objects' own kinds (NEAR: catalog types or families), for
the arm trained on hoi_gen without them ("fold_exclude_near: true"), which asks whether hoi_gen helps beyond having
objects like the test objects.

Arms per fold (configs written by `configs`): arctic (ARCTIC fold only), mixed (+ every hoi_gen sequence, natural
mix), mixed_minus (+ hoi_gen without the near kinds). Plus one reference run, "seen": ARCTIC alone with every object
in training, tested on all 278 windows, from which each fold's report takes its objects. Batch size 200 everywhere;
stats from each run's own training windows only (stats.py --fold). folds_run.py prints (and runs) every step.
Run from the BimArt root; make and configs need numpy only, check needs bimart_env:

    python preprocess/hoigen/folds.py make      # preprocess/hoigen/folds/{A,B,C}.json
    python preprocess/hoigen/folds.py configs   # preprocess/hoigen/configs/folds/*.yaml
    python preprocess/hoigen/folds.py check     # file and window counts per fold and arm, through data.py's classes
'''
import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.append(HERE)
import hoigen_utils as hu  # noqa: E402

SIZE_MIN = 0.75  # moving / fixed part area at or above which (with a flat fixed part) a level hinge is family A
FLAT_MAX = 0.15  # fixed part thinnest / longest extent at or below which a part counts as flat
FAMILIES = {"A": "two flat halves folding onto each other (level hinge)",
            "B": "a lid, cap or head on a bulky body (level hinge)",
            "C": "vertical hinge: the part swings sideways"}

# The hoi_gen objects of each ARCTIC object's kind: catalog types, or "family:<name>" for a whole catalog family.
# Every hoi_gen clip that export.py pairs with an ARCTIC object (hoigen_utils.arctic_counterpart) is covered (make
# checks it); the list also takes the kinds that rule does not match (binders, contact grills, coffee machines).
NEAR = {
    "laptop": ["laptop"],
    "notebook": ["binder"],
    "phone": ["flip_phone", "smartphone"],
    "waffleiron": ["contact_grill"],
    "box": ["family:boxes"],
    "capsulemachine": ["coffee_machine"],
    "mixer": ["stand_mixer"],
    "ketchup": ["bottle"],
    "microwave": ["microwave"],
    "espressomachine": ["coffee_machine"],
    "scissors": ["scissors", "snips"],
}
ARMS = ("arctic", "mixed", "mixed_minus")
ARCTIC_GRAVITY = "data/arctic_processed_data_gravity"
HOIGEN = "data/hoigen_processed_data"


# ------------------------------------------------------------------ geometry
def read_obj(path):
    '''Vertices and triangles (polygons fanned) of an OBJ file.'''
    v, f = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(v) + i for i in idx]
                f += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def area(v, f):
    return float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())


def flatness(v):
    '''Thinnest / longest extent along the vertices' principal axes.'''
    c = v - v.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    ext = np.sort(np.ptp(c @ vt.T, axis=0))
    return float(ext[0] / ext[-1])


def measure(meta_dir, frames):
    '''Per ARCTIC object: hinge (from arctic_frames.json), size, flatness, family.'''
    out = {}
    for c in hu.ARCTIC_CATEGORIES:
        top = read_obj(os.path.join(meta_dir, "object_vtemplates", c, "top.obj"))
        bottom = read_obj(os.path.join(meta_dir, "object_vtemplates", c, "bottom.obj"))
        hinge = frames["objects"][c]["hinge"]
        size, flat = area(*top) / area(*bottom), flatness(bottom[0])
        fam = "C" if hinge == "vertical" else ("A" if size >= SIZE_MIN and flat <= FLAT_MAX else "B")
        out[c] = {"hinge": hinge, "hinge_up_cos": frames["objects"][c]["hinge_up_cos"], "size": round(size, 3),
                  "flatness": round(flat, 3), "family": fam}
    return out


# ------------------------------------------------------------------ hoi_gen kinds
def hoigen_kinds(clips_path, catalog_path):
    '''Object key -> (catalog type, catalog family, export.py's ARCTIC counterpart or None) for every exported clip.'''
    cat = {}
    with open(catalog_path) as f:
        for line in f:
            r = json.loads(line)
            cat[r["uid"].replace("/", "__")] = r
    kinds = {}
    with open(clips_path) as f:
        for line in f:
            r = json.loads(line)
            c = cat[r["folder"]]
            cp = (r.get("template_frame") or {}).get("arctic_counterpart")
            kinds.setdefault(r["key"], (c["type"], c["family"], set()))[2].add(cp)
    return kinds


def near_keys(objects, kinds):
    '''hoi_gen object keys of the held-out objects' kinds, and their count per kind.'''
    keys, by_kind = set(), collections.Counter()
    for o in objects:
        for kind in NEAR[o]:
            for k, (t, fam, _) in kinds.items():
                if (kind == "family:" + fam) or kind == t:
                    if k not in keys:
                        by_kind[kind] += 1
                    keys.add(k)
    return sorted(keys), dict(by_kind)


def make(args):
    with open(args.frames) as f:
        frames = json.load(f)
    objs = measure(args.arctic_meta, frames)
    kinds = hoigen_kinds(args.clips, args.catalog)
    # every exported counterpart must fall under its ARCTIC object's NEAR kinds
    for o in hu.ARCTIC_CATEGORIES:
        mine = set(near_keys([o], kinds)[0])
        missed = sorted(k for k, (_, _, cps) in kinds.items() if o in cps and k not in mine)
        assert not missed, "%s counterparts outside NEAR[%r]: %s" % (o, o, missed[:5])
    os.makedirs(args.out, exist_ok=True)
    for fam in sorted(FAMILIES):
        held = [o for o in hu.ARCTIC_CATEGORIES if objs[o]["family"] == fam]
        keys, by_kind = near_keys(held, kinds)
        fold = {"name": fam, "family": FAMILIES[fam], "arctic_holdout": held,
                "objects": {o: objs[o] for o in held},
                "rule": {"vertical hinge": "C", "level hinge": "A if size >= %g and flatness <= %g, else B"
                         % (SIZE_MIN, FLAT_MAX),
                         "size": "moving part (top.obj) surface area / fixed part (bottom.obj)",
                         "flatness": "fixed part thinnest / longest extent along its principal axes"},
                "hoigen_near": {o: NEAR[o] for o in held}, "hoigen_near_objects_by_kind": by_kind,
                "hoigen_near_keys": keys,
                "made_from": {"arctic_meta": args.arctic_meta, "frames": args.frames, "clips": args.clips,
                              "catalog": args.catalog}}
        path = os.path.join(args.out, fam + ".json")
        with open(path, "w") as f:
            json.dump(fold, f, indent=1)
        print("fold %s (%s): hold out %s; hoi_gen near kinds %d of %d objects %s -> %s"
              % (fam, FAMILIES[fam], held, len(keys), len(kinds), by_kind, path))
    print("\n%-16s %-10s %6s %9s  family" % ("object", "hinge", "size", "flatness"))
    for o in hu.ARCTIC_CATEGORIES:
        m = objs[o]
        print("%-16s %-10s %6.2f %9.2f  %s" % (o, m["hinge"], m["size"], m["flatness"], m["family"]))


# ------------------------------------------------------------------ runs, names, configs
SEEN = "seen"   # the reference run: ARCTIC alone with every object in training (BimArt's own split), gravity frame
RUNS = [(f, a) for f in sorted(FAMILIES) for a in ARMS] + [(SEEN, "arctic")]
CONFIG_DIR = os.path.join(HERE, "configs", "folds")
SAMPLES = (1, 10)  # inference configs: 1 sample per window (Pen, Contact, Art, Accel) and 10 (+ APD)


def run_tag(fold, arm):
    return "%s_%s" % (SEEN, arm) if fold == SEEN else "fold%s_%s" % (fold, arm)


def exp_name(model, fold, arm):
    '''model: "contact" or "motion" -> the experiments/ folder name.'''
    return "%s_model_%s" % (model, run_tag(fold, arm))


def stats_dir(fold, arm):
    return "data/folds/%s_%s" % (fold, arm)


def config_path(kind, fold, arm, samples=1):
    '''kind: train_contact, train_motion, contact_inference, bimart_inference (BimArt-root relative path).'''
    name = "%s_%s%s.yaml" % (kind, run_tag(fold, arm), "_%dsamples" % samples if samples != 1 else "")
    return os.path.relpath(os.path.join(CONFIG_DIR, name), ROOT)


def output_dir(fold, arm, samples=1):
    '''Where BimArt's inference writes the windows (save_root_dir/exp_name/eval_output/test_<viz_prefix>).'''
    return "experiments/%s/eval_output/test_inference%s" % (
        exp_name("motion", fold, arm), "_%dsamples" % samples if samples != 1 else "")


def configs(args):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    fold_rel = lambda fam: os.path.relpath(os.path.join(args.out, fam + ".json"), ROOT)  # noqa: E731
    written = []
    for fam, arm in RUNS:
        tag, stats = run_tag(fam, arm), stats_dir(fam, arm)
        near = arm == "mixed_minus"
        if fam == SEEN:
            head = ("# Reference for the held-out object folds: ARCTIC alone with every object in training (BimArt's "
                    "own split), gravity frame,\n# batch size 200, stats from its own training windows. Its test is "
                    "BimArt's 278 windows; each fold's report takes\n# that fold's objects from it. Written by "
                    "preprocess/hoigen/folds.py configs; rerun it rather than editing.\n")
            fold_line, fold_data = "", ""
        else:
            head = ("# Held-out object fold %s (%s), arm %s. Written by preprocess/hoigen/folds.py configs; "
                    "rerun it rather than editing.\n" % (fam, FAMILIES[fam], arm))
            fold_line, fold_data = "fold: %s\n" % fold_rel(fam), "  fold: %s\n" % fold_rel(fam)
        files = {}
        if arm == "arctic":
            files[config_path("train_contact", fam, arm)] = (
                "inherit: config_files/train_contact_config.yaml\nexp_name: %s\nbase_dir: %s\n"
                "stat_dict_path: %s/contact_norm_stats.pkl\nbatch_size: 200\n%s"
                % (exp_name("contact", fam, arm), ARCTIC_GRAVITY, stats, fold_line))
            files[config_path("train_motion", fam, arm)] = (
                "inherit: config_files/train_motion_config.yaml\nexp_name: %s\ndata:\n  base_dir: %s\n"
                "  stat_dict_path: %s/motion_norm_stats.pkl\n%strain:\n  train_batch_size: 200\n"
                % (exp_name("motion", fam, arm), ARCTIC_GRAVITY, stats, fold_data))
        else:
            files[config_path("train_contact", fam, arm)] = (
                "inherit: preprocess/hoigen/configs/train_contact_mixed.yaml\nexp_name: %s\n"
                "stat_dict_path: %s/contact_norm_stats.pkl\n%sfold_exclude_near: %s\n"
                % (exp_name("contact", fam, arm), stats, fold_line, str(near).lower()))
            files[config_path("train_motion", fam, arm)] = (
                "inherit: preprocess/hoigen/configs/train_motion_mixed.yaml\nexp_name: %s\ndata:\n"
                "  stat_dict_path: %s/motion_norm_stats.pkl\n%s  fold_exclude_near: %s\n"
                % (exp_name("motion", fam, arm), stats, fold_data, str(near).lower()))
        files[config_path("contact_inference", fam, arm)] = (
            "inherit: %s\nnum_epochs: 0\nload_pretrained: true\npretrained_model_path: model_final.pth\n"
            % config_path("train_contact", fam, arm))
        files[config_path("bimart_inference", fam, arm)] = (
            "inherit: preprocess/hoigen/configs/bimart_inference_hoigen_on_arctic_gravity.yaml\n"
            "exp_name: %s\ndata:\n  base_dir: %s\n  stat_dict_path: %s/motion_norm_stats.pkl\n%s"
            "test:\n  contact_config_file: %s\n"
            % (exp_name("motion", fam, arm), ARCTIC_GRAVITY, stats, fold_data, config_path("contact_inference", fam, arm)))
        for n in SAMPLES[1:]:
            files[config_path("bimart_inference", fam, arm, n)] = (
                "inherit: %s\nviz:\n  viz_prefix: inference_%dsamples\ntest:\n  n_sample: %d\n"
                % (config_path("bimart_inference", fam, arm), n, n))
        for path, body in files.items():
            with open(os.path.join(ROOT, path), "w") as f:
                f.write(head + body)
            written.append(path)
    print("wrote %d configs to %s" % (len(written), CONFIG_DIR))


# ------------------------------------------------------------------ check
def arctic_windows(files, split, raw_dir):
    '''Windows of ARCTIC feature files by BimArt's rules (train: every start; test: non-overlapping), from the raw
    sequence lengths (the features have the raw sequences' frames).'''
    n = 0
    for f in files:
        name = os.path.basename(f).split("_processed_")[0]
        T = len(np.load(os.path.join(raw_dir, "raw_seqs", os.path.basename(os.path.dirname(f)), name + ".object.npy")))
        if split == "train":
            n += len(hu.arctic_train_starts(T))
        else:
            end, s = T - hu.PRED_HORIZON - hu.ARCTIC_BASE_FRAME, hu.ARCTIC_BASE_FRAME
            while s + hu.PRED_HORIZON < end:
                n, s = n + 1, s + hu.PRED_HORIZON
    return n


def to_hand(obj_file):
    return obj_file[:-len("_processed_obj_features.npy")] + "_processed_hand_features.npy"


def check(args):
    '''Builds the file lists of every fold and arm through data.py's dataset classes (their split methods only,
    no feature loading) and checks: training has no held-out object, the test is exactly the held-out objects'
    four official sequences each, mixed_minus has no near-kind hoi_gen object, every ARCTIC object is held out
    exactly once. Prints sequence and window counts.'''
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    from preprocess.hoigen import data
    clip_windows = {}
    with open(args.clips) as f:
        for line in f:
            r = json.loads(line)
            clip_windows["%s/%s/%s" % (r["key"], r["subject"], r["seq"])] = r["train_windows"]
    held_all = []
    for fam in sorted(FAMILIES):
        fold_file = os.path.join(args.out, fam + ".json")
        fold = hu.load_fold(fold_file)
        held = set(fold["arctic_holdout"])
        held_all += sorted(held)
        for arm in ARMS:
            cfg = {"data": {"fold": fold_file, "fold_exclude_near": arm == "mixed_minus"}}
            data.set_fold(cfg)
            md = data.ArcticFrameMotionDataset.__new__(data.ArcticFrameMotionDataset)
            md.base_dir = args.arctic_dir
            md.get_train_test_split()
            cd = data.ArcticFrameContactData.__new__(data.ArcticFrameContactData)
            cd.base_dir = args.arctic_dir
            cd.__get_file_paths__()
            tr, te = md.data_files["train"]["obj_process_files"], md.data_files["test"]["obj_process_files"]
            assert tr == cd.data_files["train"]["process_files"] and te == cd.data_files["test"]["process_files"]
            assert [to_hand(f) for f in tr] == md.data_files["train"]["hand_process_files"]
            assert not {hu.arctic_category(f) for f in tr} & held, "held-out object in training"
            per = collections.Counter(hu.arctic_category(f) for f in te)
            assert set(per) == held and set(per.values()) == {4}, per
            line = "fold %s %-11s ARCTIC train %3d seqs %6d windows | test %2d seqs %3d windows" % (
                fam, arm, len(tr), arctic_windows(tr, "train", args.arctic_raw), len(te),
                arctic_windows(te, "test", args.arctic_raw))
            if arm != "arctic":
                hm = data.HoiGenMotionDataset.__new__(data.HoiGenMotionDataset)
                hm.base_dir, hm.cfg = args.hoigen_dir, {"data": {}}
                hm.get_train_test_split()
                hc = data.HoiGenContactData.__new__(data.HoiGenContactData)
                hc.base_dir = args.hoigen_dir
                hc.__get_file_paths__()
                rels = [os.path.relpath(h, args.hoigen_dir).split("_processed_hand_features")[0]
                        for h in hm.data_files["train"]["hand_process_files"]]
                assert [to_hand(f) for f in hc.data_files["train"]["process_files"]] == \
                    hm.data_files["train"]["hand_process_files"]
                keys = {r.split("/")[0] for r in rels}
                near = set(fold["hoigen_near_keys"])
                if arm == "mixed_minus":
                    assert not keys & near, "near-kind hoi_gen object in mixed_minus"
                else:
                    assert near <= keys
                line += " | hoi_gen %4d seqs %6d windows" % (len(rels), sum(clip_windows[r] for r in rels))
            print(line)
    assert sorted(held_all) == sorted(hu.ARCTIC_CATEGORIES), held_all
    data.set_fold({})
    print("check passed: every ARCTIC object held out exactly once; training never holds a held-out object; "
          "each test is its objects' 4 official sequences")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["make", "configs", "check"])
    p.add_argument("--out", default=os.path.join(HERE, "folds"), help="fold files folder")
    p.add_argument("--arctic_meta", default="data/arctic_raw/meta", help="ARCTIC meta (object_vtemplates)")
    p.add_argument("--arctic_raw", default="data/arctic_raw", help="ARCTIC raw data (raw_seqs, for window counts)")
    p.add_argument("--frames", default=os.path.join(HERE, "arctic_frames.json"), help="arctic_frame.py's frames file")
    p.add_argument("--clips", default="data/hoigen_raw/clips.jsonl", help="export.py's clip list")
    p.add_argument("--catalog", default="/data/lishiqi/art/hoi_gen/_DATA/catalog.jsonl", help="hoi_gen catalog")
    p.add_argument("--arctic_dir", default=ARCTIC_GRAVITY, help="ARCTIC features (check)")
    p.add_argument("--hoigen_dir", default=HOIGEN, help="hoi_gen features (check)")
    args = p.parse_args()
    {"make": make, "configs": configs, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
