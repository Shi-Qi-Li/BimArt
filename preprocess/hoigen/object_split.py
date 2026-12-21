'''
A train / test split of the hoi_gen clips by OBJECT, for testing BimArt on hoi_gen objects it has never seen: an
ARCTIC-trained model directly, and a model trained on the split's training objects. Two test sets:

  * new_family:   every object of some whole catalog families (none of them holds an ARCTIC-like type, folds.NEAR):
                  new to both models, at the family level;
  * new_instance: whole generator groups of types that stay in training (each such type keeps at least one group and
                  half of its objects in training): new objects of known types.

Leakage rules (each hoi_gen object has exactly one clip, so splitting objects splits clips):
  * a generator group, (source, source_label) in the catalog (e.g. the 169 aoc laptops made from one prompt), never
    straddles train and test; neither do objects of two groups whose shapes are near-identical (mean symmetric
    Chamfer distance below --dup_rel of the larger bounding-box diagonal, template points in the gravity frame);
  * no type or family of new_family has an object in train or new_instance (checked; three generator groups span
    two families, so holding out e.g. input_devices would pull 11 remote controls into new_family while other remote
    controls stay in training: make refuses);
  * the gravity-frame export (export.py, the default) frames each object from its own shape; it uses no ARCTIC
    object. The original-frame export turns some clips to ARCTIC's templates: do not test on it.
Nothing about the split depends on the features or stats; stats for a model trained on the split must come from its
training objects only (stats.py --hoigen_split).

Test windows: per test object, the --win_family / --win_instance non-overlapping 64-frame windows (BimArt's test
windows, hoigen_utils.split_windows "test") where the joint turns the most (max - min angle in the window), ties to
the earliest. The loaders (data.py, config key `hoigen_split`) test on exactly these windows.

Run from the BimArt root, in `art` or `bimart_env` (numpy + scipy):

    python preprocess/hoigen/object_split.py make      # -> preprocess/hoigen/splits/objects.json
    python preprocess/hoigen/object_split.py check     # the rules above, on the file as written
    python preprocess/hoigen/object_split.py check --base_dir data/hoigen_processed_data   # + its features exist

make is deterministic (--seed); it also records, per test object, its nearest training shape (an audit: no test
object of the committed split has a training shape within 1% of its size).
'''
import argparse
import collections
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.append(HERE)
import hoigen_utils as hu  # noqa: E402

FAMILIES = ["decor", "cameras", "wrenches", "eyewear", "time_and_globes", "optics", "mechanical_hand_tools",
            "security", "audio"]
# folds.NEAR: the catalog types (and "family:<name>") of ARCTIC's 11 objects' kinds
NEAR = {"laptop", "binder", "flip_phone", "smartphone", "contact_grill", "family:boxes", "coffee_machine",
        "stand_mixer", "bottle", "microwave", "scissors", "snips"}
SETS = ("new_family", "new_instance")
POINTS = 1000      # template points per object for the shape comparisons
GRID, CUBE = 12, 0.6  # voxel prefilter: 12^3 cells in a 60 cm cube around the object's box centre


def arctic_like(c):
    return c["type"] in NEAR or ("family:" + c["family"]) in NEAR


# ------------------------------------------------------------------ inputs
def load_clips(raw_dir, catalog):
    '''clips.jsonl rows with their catalog record ("cat") and rel ("<key>/<source>/<seq>", as split.json).'''
    cat = {}
    with open(catalog) as f:
        for line in f:
            r = json.loads(line)
            cat[r["uid"].replace("/", "__")] = r
    rows = []
    with open(os.path.join(raw_dir, "clips.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            r["cat"] = cat[r["folder"]]
            r["rel"] = "%s/%s/%s" % (r["key"], r["subject"], r["seq"])
            r["group"] = "%s/%s" % (r["subject"], r["cat"]["source_label"])
            rows.append(r)
    keys = [r["key"] for r in rows]
    assert len(set(keys)) == len(keys), "one clip per object expected"
    return rows


def window_turns(raw_dir, r):
    '''BimArt's non-overlapping test windows of a clip and the joint's turn in each: [[start, degrees], ...].'''
    stem = os.path.join(raw_dir, "raw_seqs", r["subject"], r["seq"])
    hs = np.load(stem + ".hand_state.npy")
    angle = np.load(stem + ".object.npy")[:, 0]
    starts = hu.split_windows(hs, "test")
    return [[int(s), round(float(np.degrees(np.ptp(angle[s:s + hu.PRED_HORIZON]))), 1)] for s in starts]


class Shapes:
    '''Template points (gravity frame, metres) per object, for near-duplicate and nearest-shape queries.
    points: {key: [N, 3]} to use instead of the templates in raw_dir (prismatic_split.py).'''

    def __init__(self, raw_dir, rows, points=None):
        from scipy.spatial import cKDTree
        rng = np.random.default_rng(0)
        self.keys = [r["key"] for r in rows]
        self.pts, self.diag, desc = {}, {}, []
        for k in self.keys:
            v = points[k] if points is not None else \
                np.load(os.path.join(raw_dir, "meta", "object_vtemplates", k, "template.npz"))["verts"]
            p = v[rng.choice(len(v), POINTS, replace=False)]
            self.pts[k], self.diag[k] = p, float(np.linalg.norm(v.max(0) - v.min(0)))
            desc.append(self.voxels(p))
        self.desc = np.array(desc)
        self.row = {k: i for i, k in enumerate(self.keys)}
        self.tree = {k: cKDTree(p) for k, p in self.pts.items()}

    @staticmethod
    def voxels(p):
        c = (p.max(0) + p.min(0)) / 2
        q = np.clip(((p - c) / CUBE + 0.5) * GRID, 0, GRID - 1).astype(int)
        h = np.zeros((GRID,) * 3)
        np.add.at(h, (q[:, 0], q[:, 1], q[:, 2]), 1)
        return h.ravel() / np.linalg.norm(h)

    def rel_chamfer(self, a, b):
        ch = (self.tree[b].query(self.pts[a])[0].mean() + self.tree[a].query(self.pts[b])[0].mean()) / 2
        return float(ch / max(self.diag[a], self.diag[b]))

    def near_duplicates(self, rel_max, top=15):
        '''Pairs (a, b, rel) with rel < rel_max among each object's `top` voxel-nearest objects.'''
        sim = self.desc @ self.desc.T
        out = {}
        for i, a in enumerate(self.keys):
            for j in np.argsort(-sim[i])[1:top + 1]:
                b = self.keys[j]
                pair = tuple(sorted((a, b)))
                if pair not in out:
                    out[pair] = self.rel_chamfer(a, b)
        return [(a, b, r) for (a, b), r in sorted(out.items()) if r < rel_max]

    def nearest(self, key, pool, top=40):
        '''(rel Chamfer, key) of the nearest object of pool, among its `top` voxel-nearest.'''
        idx = np.array([self.row[k] for k in pool])
        sims = self.desc[idx] @ self.desc[self.row[key]]
        return min((self.rel_chamfer(key, pool[j]), pool[j]) for j in np.argsort(-sims)[:top])


# ------------------------------------------------------------------ the split
def assign(rows, units, families, inst_frac, type_cap, max_unit_frac, seed):
    '''unit -> "new_family" / "new_instance" / "train" (see the module doc).'''
    by = {r["key"]: r for r in rows}
    where = {}
    for u, ks in units.items():
        if any(by[k]["cat"]["family"] in families for k in ks):
            where[u] = "new_family"
    rng = random.Random(seed)
    by_type = collections.defaultdict(list)
    for u in sorted(units):
        if u not in where:
            by_type[collections.Counter(by[k]["cat"]["type"] for k in units[u]).most_common(1)[0][0]].append(u)
    for t in sorted(by_type):
        us = list(by_type[t])
        n_type = sum(len(units[u]) for u in us)
        cap = min(inst_frac * n_type, type_cap)
        rng.shuffle(us)
        held = 0
        for u in sorted(us, key=lambda u: len(units[u])):
            left = [x for x in us if x not in where and x != u]
            if not left or sum(len(units[x]) for x in left) < n_type / 2:
                break
            if held >= cap:
                break
            if len(units[u]) > max_unit_frac * n_type or held + len(units[u]) > max(1, round(cap * 1.5)):
                continue
            where[u] = "new_instance"
            held += len(units[u])
    return {k: where.get(u, "train") for u, ks in units.items() for k in ks}


def problems(split_of, rows):
    '''The leakage rules, on a key -> set mapping. Returns a list of messages (empty: fine).'''
    by = {r["key"]: r for r in rows}
    out = []
    groups = collections.defaultdict(set)
    for r in rows:
        groups[r["group"]].add(split_of[r["key"]])
    out += ["generator group %s in %s" % (g, sorted(s)) for g, s in sorted(groups.items()) if len(s) > 1]
    fam = [k for k in split_of if split_of[k] == "new_family"]
    types, fams = {by[k]["cat"]["type"] for k in fam}, {by[k]["cat"]["family"] for k in fam}
    out += ["%s (%s, %s) is %s but its type or family is in new_family" % (k, by[k]["cat"]["type"],
            by[k]["cat"]["family"], split_of[k]) for k in sorted(split_of) if split_of[k] != "new_family"
            and (by[k]["cat"]["type"] in types or by[k]["cat"]["family"] in fams)]
    out += ["%s (%s) is ARCTIC-like but in new_family" % (k, by[k]["cat"]["type"]) for k in fam if arctic_like(by[k]["cat"])]
    for t in sorted({by[k]["cat"]["type"] for k in split_of if split_of[k] == "new_instance"}):
        n = [split_of[k] for k in split_of if by[k]["cat"]["type"] == t]
        if n.count("train") * 2 < len(n):
            out.append("type %s keeps %d of %d objects in train" % (t, n.count("train"), len(n)))
    return out


def make(args):
    rows = load_clips(args.raw_dir, args.catalog)
    by = {r["key"]: r for r in rows}
    families = args.families.split(",")
    unknown = set(families) - {r["cat"]["family"] for r in rows}
    if unknown:
        sys.exit("no clip of the families %s" % sorted(unknown))
    print("%d clips, %d generator groups; template shapes ..." % (len(rows), len({r["group"] for r in rows})), flush=True)
    shapes = Shapes(args.raw_dir, rows)
    dups = shapes.near_duplicates(args.dup_rel)
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    for r in rows:
        parent[find(r["key"])] = find("group:" + r["group"])
    for a, b, _ in dups:
        parent[find(a)] = find(b)
    units = collections.defaultdict(list)
    for r in rows:
        units[find(r["key"])].append(r["key"])
    merged = [sorted(ks) for ks in units.values() if len({by[k]["group"] for k in ks}) > 1]
    split_of = assign(rows, units, families, args.inst_frac, args.type_cap, args.max_unit_frac, args.seed)
    bad = problems(split_of, rows)
    if bad:
        sys.exit("the split breaks the leakage rules:\n  " + "\n  ".join(bad[:20]))
    train_keys = sorted(k for k in split_of if split_of[k] == "train")
    per_obj = {"new_family": args.win_family, "new_instance": args.win_instance}
    test = {}
    for k in sorted(k for k in split_of if split_of[k] != "train"):
        r = by[k]
        turns = window_turns(args.raw_dir, r)
        assert len(turns) == r["test_windows"], k
        chosen = sorted(sorted(turns, key=lambda w: (-w[1], w[0]))[:per_obj[split_of[k]]])
        near_rel, near_key = shapes.nearest(k, train_keys)
        test[r["rel"]] = {"set": split_of[k], "key": k, "type": r["cat"]["type"], "family": r["cat"]["family"],
                          "domain": r["cat"]["domain"], "source": r["subject"], "group": r["group"],
                          "joint_type": r["joint_type"], "hinge": r["template_frame"]["hinge"],
                          "arctic_like": arctic_like(r["cat"]),
                          "windows": [s for s, _ in chosen], "turn_deg": [t for _, t in chosen],
                          "nearest_train": near_key, "nearest_train_chamfer_rel": round(near_rel, 4)}
    counts = {}
    for s in ("train",) + SETS:
        ks = [k for k in split_of if split_of[k] == s]
        c = {"objects": len(ks), "types": len({by[k]["cat"]["type"] for k in ks}),
             "families": len({by[k]["cat"]["family"] for k in ks})}
        if s != "train":
            obj = [o for o in test.values() if o["set"] == s]
            near = np.array([o["nearest_train_chamfer_rel"] for o in obj])
            c.update(windows=sum(len(o["windows"]) for o in obj),
                     windows_turning_10deg=sum(t >= 10 for o in obj for t in o["turn_deg"]),
                     arctic_like=sum(o["arctic_like"] for o in obj), continuous=sum(o["joint_type"] == "continuous" for o in obj),
                     vertical_hinge=sum(o["hinge"] == "vertical" for o in obj),
                     nearest_train_chamfer_rel={"min": round(float(near.min()), 4), "median": round(float(np.median(near)), 4)},
                     nearest_train_same_type=sum(by[o["nearest_train"]]["cat"]["type"] == o["type"] for o in obj))
        counts[s] = c
    out = {"rule": "preprocess/hoigen/object_split.py (module doc): whole families -> new_family, whole generator "
                   "groups of kept types -> new_instance, the rest train; chosen test windows per test object",
           "args": {k: v for k, v in vars(args).items() if k != "cmd"},
           "families": families, "counts": counts,
           "merged_by_shape": merged, "near_duplicate_pairs": [[a, b, round(rel, 4)] for a, b, rel in dups],
           "train": sorted(by[k]["rel"] for k in train_keys), "test": sorted(test), "test_objects": test}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    for s, c in counts.items():
        print("%-12s %s" % (s, json.dumps(c)))
    print("wrote", args.out)


def check(args):
    rows = load_clips(args.raw_dir, args.catalog)
    by_rel = {r["rel"]: r for r in rows}
    sp = hu.load_object_split(args.split)
    bad = []
    train, test = set(sp["train"]), set(sp["test"])
    bad += ["in train and test: %s" % sorted(train & test)[:5]] if train & test else []
    bad += ["not in clips.jsonl: %s" % sorted((train | test) - set(by_rel))[:5]] if (train | test) - set(by_rel) else []
    bad += ["clips in neither split: %s" % sorted(set(by_rel) - train - test)[:5]] if set(by_rel) - train - test else []
    if set(sp["test_objects"]) != test:
        bad.append("test_objects differs from test")
    if not bad:
        split_of = {by_rel[rel]["key"]: "train" for rel in train}
        split_of.update({by_rel[rel]["key"]: sp["test_objects"][rel]["set"] for rel in test})
        bad += problems(split_of, rows)
        for rel in sorted(test):
            r, o = by_rel[rel], sp["test_objects"][rel]
            stem = os.path.join(args.raw_dir, "raw_seqs", r["subject"], r["seq"])
            starts = hu.split_windows(np.load(stem + ".hand_state.npy"), "test")
            if not o["windows"] or set(o["windows"]) - set(starts):
                bad.append("%s: windows %s not among its test windows" % (rel, o["windows"]))
    if args.base_dir and not bad:
        have = hu.load_split(args.base_dir)
        have = set(have["train"]) | set(have["test"])
        missing = sorted((train | test) - have)
        bad += ["%d clips have no features in %s, e.g. %s" % (len(missing), args.base_dir, missing[:3])] if missing else []
        for rel in sorted(test):
            hs = np.load(hu.processed_paths(args.base_dir, rel)[0], allow_pickle=True).item()["hand_state"]
            if set(sp["test_objects"][rel]["windows"]) - set(hu.split_windows(hs, "test")):
                bad.append("%s: chosen windows are not test windows of its features in %s" % (rel, args.base_dir))
    if bad:
        sys.exit("FAILED\n  " + "\n  ".join(bad[:30]))
    w = collections.Counter()
    for o in sp["test_objects"].values():
        w[o["set"]] += len(o["windows"])
    print("ok: %d train / %d test objects (%s), test windows %s%s"
          % (len(train), len(test), dict(collections.Counter(o["set"] for o in sp["test_objects"].values())), dict(w),
             ", features in %s" % args.base_dir if args.base_dir else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["make", "check"])
    p.add_argument("--raw_dir", default="data/hoigen_raw", help="export.py output (gravity frame)")
    p.add_argument("--catalog", default="/data/lishiqi/art/hoi_gen/_DATA/catalog.jsonl", help="hoi_gen catalog")
    p.add_argument("--out", default=os.path.join(HERE, "splits", "objects.json"), help="make: the split file")
    p.add_argument("--split", default=os.path.join(HERE, "splits", "objects.json"), help="check: the split file")
    p.add_argument("--base_dir", default=None, help="check: also check the features of this folder (features.py output)")
    p.add_argument("--families", default=",".join(FAMILIES), help="catalog families held out whole (new_family)")
    p.add_argument("--inst_frac", type=float, default=0.06, help="new_instance: share of each kept type held out")
    p.add_argument("--type_cap", type=int, default=10, help="new_instance: at most this many objects per type")
    p.add_argument("--max_unit_frac", type=float, default=0.35, help="new_instance: skip groups above this share of their type")
    p.add_argument("--win_family", type=int, default=2, help="test windows per new_family object")
    p.add_argument("--win_instance", type=int, default=1, help="test windows per new_instance object")
    p.add_argument("--dup_rel", type=float, default=0.01, help="near-identical shapes: Chamfer / bbox diagonal below this")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    make(args) if args.cmd == "make" else check(args)


if __name__ == "__main__":
    main()
