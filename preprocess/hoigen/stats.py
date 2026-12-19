'''
Normalization statistics for BimArt on the converted hoi_gen data, in the format of assets/motion_norm_stats.pkl
and assets/contact_norm_stats.pkl (BimArt ships those for ARCTIC without the script that made them). Run in
`bimart_env` from the BimArt root, after features.py:

    python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_data --workers 24

Mean and standard deviation per feature dimension over every frame of every train window (windows overlap, so a
frame counts once per window that holds it, as when training iterates the dataset). The features are assembled by
the datasets' own subsample() (BimArt's code), one sequence at a time. Writes motion_norm_stats.pkl and
contact_norm_stats.pkl into --base_dir. The contact file's prev_* entries, which BimArt's loaders never use, repeat
the matching current-frame statistics.

Shared translation spread (default; --no-shared_translation_std turns it off): the three global-state dimensions
that hold the object's translation since the frame before the window (dims 3-5) get one standard deviation, the
root of the mean of their three variances, in both files; their means and every other dimension stay per
dimension. hoi_gen objects almost never move sideways (std ~1 mm against 14 / 28 mm front-back / up), so a per-axis
std would turn the sideways motion of a test set like ARCTIC's into inputs ~150 training stds away; one shared
spread keeps them at ~10-16. It uses only the training windows. norm_stats_info.json records which was used.

hoi_gen + ARCTIC (the mixed training of data.py's MixedMotionDataset / MixedContactData): --arctic_dir adds ARCTIC's
training sequences (BimArt's split and windows, e.g. data/arctic_processed_data_gravity) to the same moments, so
the stats cover every window the mixed training iterates, once; --out_dir says where to write them:

    python preprocess/hoigen/stats.py --arctic_dir data/arctic_processed_data_gravity --out_dir data/hoigen_arctic_mixed

ARCTIC alone (the ARCTIC-only baseline in the gravity frame): --base_dir "". With --no-shared_translation_std this is
BimArt's own recipe, one std per dimension, as in its shipped assets/*_norm_stats.pkl:

    python preprocess/hoigen/stats.py --base_dir "" --arctic_dir data/arctic_processed_data_gravity \
           --no-shared_translation_std --contact_translation_from assets/contact_norm_stats.pkl \
           --out_dir data/arctic_gravity_stats

Held-out object folds (folds.py): --fold <fold file> leaves the held-out ARCTIC objects out of the training windows,
--fold_exclude_near also the fold's near-kind hoi_gen objects, so the stats see only the arm's own training data:

    python preprocess/hoigen/stats.py --base_dir "" --arctic_dir data/arctic_processed_data_gravity \
           --no-shared_translation_std --fold preprocess/hoigen/folds/C.json --out_dir data/folds/C_arctic
    python preprocess/hoigen/stats.py --arctic_dir data/arctic_processed_data_gravity \
           --fold preprocess/hoigen/folds/C.json --out_dir data/folds/C_mixed           # + --fold_exclude_near: C_mixed_minus

ARCTIC sequence kinds (configs/use_only/): --arctic_kinds use keeps only ARCTIC's "use" training sequences (the
datasets' arctic_kinds key). The two use-only arms, ARCTIC alone and hoi_gen + ARCTIC, in ARCTIC's original frame:

    python preprocess/hoigen/stats.py --base_dir "" --arctic_dir data/arctic_processed_data \
           --no-shared_translation_std --arctic_kinds use --out_dir data/use_only/arctic
    python preprocess/hoigen/stats.py --base_dir data/hoigen_processed_data_arctic_original \
           --arctic_dir data/arctic_processed_data --arctic_kinds use --out_dir data/use_only/mixed

Object split of the hoi_gen clips (object_split.py): --hoigen_split <split file> takes the hoi_gen training sequences
from that file (its training objects only) instead of <base_dir>/split.json, so no test object enters the stats:

    python preprocess/hoigen/stats.py --hoigen_split preprocess/hoigen/splits/objects.json --out_dir data/object_split/hoigen

On ARCTIC's original frame this reproduces assets/motion_norm_stats.pkl (max diff 5e-4) and, except for the object
translation, assets/contact_norm_stats.pkl (1e-3 to 8e-3): BimArt's shipped contact translation std is 19 / 19 / 25 mm,
these 64-frame windows give 62 / 57 / 72 mm. Re-framing changes neither translation nor scale, so
--contact_translation_from copies those dimensions (3-6) from BimArt's file: a model trained with these stats gets the
same translation and scale inputs as one trained on the original frame.
'''
import argparse
import copy
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.append(p)
import hoigen_utils as hu  # noqa: E402


TRANS = slice(3, 6)  # global states: [rotation (3), translation since the frame before the window (3), scale]


class Moments:
    '''Per-dimension count, mean and M2 (Chan et al. parallel update), float64.'''

    def __init__(self):
        self.n, self.mean, self.m2 = 0, None, None

    def add(self, x):
        x = np.asarray(x, np.float64).reshape(-1, np.shape(x)[-1])
        n, mean = len(x), x.mean(0)
        m2 = ((x - mean) ** 2).sum(0)
        self.merge(n, mean, m2)

    def merge(self, n, mean, m2):
        if self.n == 0:
            self.n, self.mean, self.m2 = n, mean, m2
            return
        tot = self.n + n
        d = mean - self.mean
        self.mean = self.mean + d * n / tot
        self.m2 = self.m2 + m2 + d ** 2 * self.n * n / tot
        self.n = tot

    def std(self):
        return np.sqrt(self.m2 / self.n)


def sequence_moments(job):
    source, item, base_dir, pred_horizon, max_no_hand_frac = job
    from preprocess.hoigen.data import HoiGenContactData, HoiGenMotionDataset
    if source == "hoigen":  # item: "<key>/<source>/<sequence>"
        rel = item
        hand_file, obj_file = hu.processed_paths(base_dir, rel)
    else:                   # ARCTIC, item: its hand feature file (BimArt's split)
        hand_file, obj_file = item, item.replace("_processed_hand_features.npy", "_processed_obj_features.npy")
        rel = os.path.basename(hand_file)
    hand = np.load(hand_file, allow_pickle=True).item()
    obj = np.load(obj_file, allow_pickle=True).item()
    key = hand["category"]
    mesh = {key: {"scale": SCALES[key]}}
    if source == "hoigen":
        starts = hu.split_windows(hand["hand_state"], "train", pred_horizon, max_no_hand_frac)
    else:
        starts = hu.arctic_train_starts(len(obj["obj_world_state"]), pred_horizon)

    md = HoiGenMotionDataset.__new__(HoiGenMotionDataset)  # only the attributes subsample() reads
    md.cfg = {"data": {"num_bps_points": 512}}
    md.return_aux_info, md.bps_feature_dim, md.num_bps_points, md.mesh_dict = False, 3, 1024, mesh
    cd = HoiGenContactData.__new__(HoiGenContactData)
    cd.process_data_all, cd.mesh_dict, cd.pred_horizon, cd.split, cd.return_aux_info = [obj], mesh, pred_horizon, "train", False

    m = {k: Moments() for k in ("action", "object", "contact_points", "global_states")}
    c = {k: Moments() for k in ("action", "obj_feat", "curr_global_states")}
    for s in starts:
        d = md.subsample(s, s + pred_horizon, rel, hand, obj)
        m["action"].add(d["action"])
        for k in ("object", "contact_points", "global_states"):
            m[k].add(d["obs"][k])
        d = cd.subsample(0, s, rel)
        c["action"].add(d["action"])
        for k in ("obj_feat", "curr_global_states"):
            c[k].add(d["obs"][k])
    return {"motion": {k: (v.n, v.mean, v.m2) for k, v in m.items()},
            "contact": {k: (v.n, v.mean, v.m2) for k, v in c.items()}, "windows": len(starts), "source": source}


SCALES = {}


def init_worker(base_dirs):
    from preprocess.hoigen.data import load_arctic_mesh_dict  # hoi_gen folders always hold their own mesh dict
    os.chdir(ROOT)
    for base_dir in base_dirs:
        SCALES.update({k: v["scale"] for k, v in load_arctic_mesh_dict(base_dir).items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_dir", default="data/hoigen_processed_data", help="hoi_gen data; '' = ARCTIC alone (--arctic_dir)")
    p.add_argument("--pred_horizon", type=int, default=hu.PRED_HORIZON)
    p.add_argument("--max_no_hand_frac", type=float, default=hu.MAX_NO_HAND_FRAC)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--shared_translation_std", action=argparse.BooleanOptionalAction, default=True,
                   help="one std for the three window-relative translation dims of the global states (default); "
                        "--no-shared_translation_std keeps BimArt's one std per dimension")
    p.add_argument("--arctic_dir", default=None,
                   help="also ARCTIC's training sequences from this folder (gravity frame, arctic_frame.py output)")
    p.add_argument("--contact_translation_from", default=None,
                   help="take the translation and scale dims (3-6) of the contact file's global states from this .pkl")
    p.add_argument("--out_dir", default=None, help="where to write the stats (default: --base_dir)")
    p.add_argument("--fold", default=None, help="held-out object fold (folds.py): its ARCTIC objects are left out")
    p.add_argument("--fold_exclude_near", action="store_true", help="with --fold: also its near-kind hoi_gen objects")
    p.add_argument("--hoigen_split", default=None,
                   help="object split (object_split.py): its training objects instead of <base_dir>/split.json's")
    p.add_argument("--arctic_kinds", nargs="+", default=None, choices=hu.ARCTIC_SEQ_KINDS,
                   help="keep only these ARCTIC sequence kinds (grab, use); default both")
    args = p.parse_args()
    if not args.base_dir and not (args.arctic_dir and args.out_dir):
        p.error('--base_dir "" (ARCTIC alone) needs --arctic_dir and --out_dir')
    base_dir = os.path.abspath(args.base_dir) if args.base_dir else None
    out_dir = os.path.abspath(args.out_dir or args.base_dir)
    os.makedirs(out_dir, exist_ok=True)
    if args.fold_exclude_near and not args.fold:
        p.error("--fold_exclude_near needs --fold")
    fold = hu.load_fold(args.fold) if args.fold else None
    if args.hoigen_split and not base_dir:
        p.error("--hoigen_split needs hoi_gen data (--base_dir)")
    train = hu.load_split(base_dir)["train"] if base_dir else []
    if args.hoigen_split:
        have = set(train) | set(hu.load_split(base_dir)["test"])
        train = list(hu.load_object_split(args.hoigen_split)["train"])
        missing = sorted(set(train) - have)
        if missing:
            p.error("%d training clips of %s have no features in %s, e.g. %s" % (len(missing), args.hoigen_split,
                                                                               base_dir, missing[:3]))
    if fold:
        train = hu.fold_hoigen_rels(train, fold, args.fold_exclude_near)
    motion = {k: Moments() for k in ("action", "object", "contact_points", "global_states")}
    contact = {k: Moments() for k in ("action", "obj_feat", "curr_global_states")}
    windows, by_source = 0, {}
    jobs = [("hoigen", rel, base_dir, args.pred_horizon, args.max_no_hand_frac) for rel in train]
    mesh_dirs = [base_dir] if base_dir else []
    if args.arctic_dir:
        arctic_dir = os.path.abspath(args.arctic_dir)
        arctic_train = hu.arctic_split_files(arctic_dir, "train", "hand")
        if fold:
            arctic_train = hu.fold_arctic_files(arctic_train, fold, "train")
        if args.arctic_kinds:
            arctic_train = hu.kind_arctic_files(arctic_train, args.arctic_kinds)
        jobs += [("arctic", f, arctic_dir, args.pred_horizon, args.max_no_hand_frac) for f in arctic_train]
        mesh_dirs.append(arctic_dir)
    with Pool(args.workers, initializer=init_worker, initargs=(mesh_dirs,)) as pool:
        for i, r in enumerate(pool.imap_unordered(sequence_moments, jobs, chunksize=2)):
            windows += r["windows"]
            by_source[r["source"]] = by_source.get(r["source"], 0) + r["windows"]
            for k, v in r["motion"].items():
                if v[0]:
                    motion[k].merge(*v)
            for k, v in r["contact"].items():
                if v[0]:
                    contact[k].merge(*v)
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                print("%d / %d sequences, %d windows" % (i + 1, len(jobs), windows), flush=True)

    def entry(mo, shape=None):
        mean, std = mo.mean.astype(np.float32), mo.std().astype(np.float32)
        return {"mean": mean if shape is None else mean.reshape(shape),
                "std": std if shape is None else std.reshape(shape)}

    motion_stats = {k: entry(v) for k, v in motion.items()}
    contact_stats = {"action": entry(contact["action"]), "obj_feat": entry(contact["obj_feat"]),
                     "curr_global_states": entry(contact["curr_global_states"], (1, -1))}
    info = {"train_windows": windows, "train_windows_by_source": by_source, "frames": int(motion["action"].n),
            "sources": {"hoigen": base_dir, "arctic": os.path.abspath(args.arctic_dir) if args.arctic_dir else None},
            "recipe": "mean and std per dimension over every frame of every train window (BimArt's)",
            "shared_translation_std": bool(args.shared_translation_std),
            "fold": None if not fold else {"file": args.fold, "arctic_holdout": fold["arctic_holdout"],
                                           "exclude_near": bool(args.fold_exclude_near),
                                           "hoigen_sequences": len(train)},
            "arctic_kinds": sorted(args.arctic_kinds) if args.arctic_kinds else None,
            "hoigen_split": None if not args.hoigen_split else {"file": args.hoigen_split, "hoigen_sequences": len(train)}}
    for name, st in (("motion global_states", motion_stats["global_states"]),
                     ("contact curr_global_states", contact_stats["curr_global_states"])):
        per_axis = st["std"][..., TRANS].astype(np.float64).reshape(-1)
        info[name] = {"translation_std_per_axis_m": per_axis.tolist()}
        if args.shared_translation_std:
            shared = float(np.sqrt((per_axis ** 2).mean()))  # one spread: root of the mean of the three variances
            st["std"][..., TRANS] = shared
            info[name]["translation_std_shared_m"] = shared
            print("%s: translation std per axis %s mm -> shared %.1f mm"
                  % (name, np.round(1000 * per_axis, 1).tolist(), 1000 * shared))
    if args.contact_translation_from:
        with open(args.contact_translation_from, "rb") as f:
            src = pickle.load(f)["curr_global_states"]
        for k in ("mean", "std"):
            contact_stats["curr_global_states"][k][..., 3:] = np.asarray(src[k]).reshape(1, -1)[..., 3:]
        info["contact_translation_from"] = args.contact_translation_from
    # copies, not aliases: pickle keeps shared objects shared, and load_stat_dict converts each entry in place
    contact_stats["prev_contact"] = copy.deepcopy(contact_stats["action"])
    contact_stats["prev_obj_feat"] = copy.deepcopy(contact_stats["obj_feat"])
    contact_stats["prev_global_states"] = copy.deepcopy(contact_stats["curr_global_states"])
    for name, stats in (("motion_norm_stats.pkl", motion_stats), ("contact_norm_stats.pkl", contact_stats)):
        with open(os.path.join(out_dir, name), "wb") as f:
            pickle.dump(stats, f)
        small = {k: float(v["std"].min()) for k, v in stats.items()}
        print("wrote %s (min std per key: %s)" % (name, ", ".join("%s %.2e" % kv for kv in small.items())))
    with open(os.path.join(out_dir, "norm_stats_info.json"), "w") as f:  # the pkls must stay in BimArt's format
        json.dump(info, f, indent=1)
    print("%d train windows (%s), %d frames -> %s" % (windows, by_source, motion["action"].n, out_dir))


if __name__ == "__main__":
    main()
