'''
A train / test split of hoi_gen's SLIDER clips (one moving joint, prismatic) by OBJECT, for a cross-joint-type study:
BimArt models trained on hinges only (ARCTIC, hoi_gen's revolute clips) tested on sliders, against models that also
trained on the split's training sliders. One test set. The split only needs hoi_gen's MANO motions and URDFs
(export.py --joint_type prismatic writes the clips for BimArt).

The clips (select): of hoi_gen's MANO motions (--mano_dir), those whose only moving joint (qpos range > MOVE_TOL, as
export.py) is prismatic, whose moving subtree translates as one rigid slider along the joint axis while every other
link stays on the base (within export.py's RIGID_TOL), whose slider travels at least --min_travel (about two
template-point spacings at BimArt's 4,000 points; smaller travel is a press: buttons, pumps, sprays, clicks), and
that have at least one of BimArt's non-overlapping 64-frame test windows (hold-span crop and window rule of
hoigen_utils) in which the slider moves at least --min_window_travel. On the 2026-12-20 data: 309 single-prismatic
clips -> 215 (91 presses, 3 not one rigid slider).

The split (make), leakage rules as object_split.py (each object has exactly one clip):
  * the unit that never straddles train and test is the generator group (source, source_label in the catalog),
    merged with groups holding a near-identical shape (mean symmetric Chamfer below --dup_rel of the larger bounding
    box diagonal; shapes compared after a principal-axes alignment, since these clips have no template frame yet);
  * compatible with the hinge split (--hinge_split, object_split.py): a slider of one of its held-out families, or
    of a generator group with hinge test objects, is a test object, so a model trained on the hinge split's train
    and this split's train has seen no object of either test set's families or generator groups;
  * types with more than one unit: whole units are held out (seeded), up to --type_frac of the type, each type
    keeping at least one unit and half its objects in train ("held_out_group": a known slider type);
  * then whole single-unit types (units of at most --max_type_unit objects, seeded order) until the test set holds
    --test_frac of the objects ("held_out_type": a slider type training has not seen).
Test windows: per test object, up to --win the non-overlapping test windows in which the slider moves the most (at
least --min_window_travel), ties to the earliest; window starts are saved-frame numbers (hoigen_utils.crop_range,
as export.py writes them). Each test object also records its nearest training slider and its nearest hinge object
(data/hoigen_raw templates) with relative Chamfer distances, and whether its type / generator group has hinge clips:
report the test set whole and by these tags.

Run from the BimArt root in the conda env `art` (hoi_gen's URDF loader):

    python preprocess/hoigen/prismatic_split.py make     # -> preprocess/hoigen/splits/prismatic_objects.json
    python preprocess/hoigen/prismatic_split.py check    # the rules above, recomputed from the data

export.py --joint_type prismatic exports exactly these clips (data/hoigen_raw_prismatic: same rules, from
hoigen_utils). The file has object_split.py's layout ("train", "test", "test_objects" with "set" and "windows"), plus "clips": rel
-> hoi_gen folder and MANO file for every object of the split.
'''
import argparse
import collections
import glob
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.append(HERE)
import hoigen_utils as hu  # noqa: E402
from object_split import Shapes  # noqa: E402

MOVE_TOL = 1e-3   # export.py
RIGID_TOL = 1e-3  # export.py
SHAPE_POINTS = 4000
UP = np.array([0.0, 1.0, 0.0])        # hoi_gen's world: y up
TOWARD = np.array([0.0, 0.0, -1.0])   # object -> person (the person faces +z)


# ------------------------------------------------------------------ the clips
def clip_facts(npz):
    '''One MANO motion -> its facts (None if it does not move exactly one joint, a prismatic one).'''
    import yourdfpy
    z = np.load(npz, allow_pickle=True)
    q = z["object_qpos"].astype(np.float64)
    if q.size == 0:
        return None
    moving = np.where(np.ptp(q, 0) > MOVE_TOL)[0]
    if len(moving) != 1:
        return None
    names = [str(n) for n in z["object_joint_names"]]
    urdf = str(z["object_urdf"])
    u = yourdfpy.URDF.load(urdf, load_meshes=False, build_scene_graph=False)
    if u.joint_map[names[moving[0]]].type != "prismatic":
        return None

    from hoi_gen.assets.urdf import load_object
    obj = load_object(urdf)
    folder = os.path.basename(os.path.dirname(npz))
    key = hu.object_key(folder)
    seq = "%s_%s" % (key, hu.motion_name(os.path.basename(npz)[:-len("_mano.npz")]))
    source = folder.split("__")[0]
    joint = obj.joint(names[moving[0]])
    qj = q[:, moving[0]]
    base = z["object_base_pose"].astype(np.float64)
    inv_base = np.linalg.inv(base)
    P = {str(ln): inv_base @ z["object_link_poses"][:, i].astype(np.float64)
         for i, ln in enumerate(z["object_link_names"])}
    mov = set(obj.descendants(joint.child))
    axis = joint.axis / np.linalg.norm(joint.axis)
    PC = P[joint.child]
    shift = np.tile(np.eye(4), (len(qj), 1, 1))
    shift[:, :3, 3] = axis[None] * (qj - qj[0])[:, None]
    rigid = float(np.abs(PC[0] @ shift - PC).max())  # the child slides along its own axis by qpos
    for ln in obj.link_meshes:
        rel = np.linalg.inv(PC) @ P[ln] if ln in mov else P[ln]
        rigid = max(rigid, float(np.abs(rel - rel[0]).max()))
    ax = base[0][:3, :3] @ PC[0][:3, :3] @ axis
    cos45 = np.cos(np.radians(45))
    axis_kind = "vertical" if abs(ax @ UP) > cos45 else ("toward_person" if abs(ax @ TOWARD) > cos45 else "lateral")
    row = {"rel": "%s/%s/%s" % (key, source, seq), "key": key, "folder": folder, "npz": npz, "source": source,
           "joint": joint.name, "travel_m": float(np.ptp(qj)), "rigid_err_m": rigid, "axis": axis_kind}
    crop = hu.crop_range(z["hand_state"])
    if crop is None:
        row["windows"] = []
        return row
    lo, hi = crop
    qc = qj[lo:hi + 1]
    row["windows"] = [[s, round(t, 5)] for s, t in hu.test_window_travel(qc, z["hand_state"][lo:hi + 1])]
    row["crop"] = [int(lo), int(hi)]
    return row


def select(mano_dir, catalog, min_travel, min_window_travel, workers):
    '''The usable slider clips, sorted by rel, each with its catalog record ("cat") and generator group.'''
    files = sorted(glob.glob(os.path.join(mano_dir, "*", "*_mano.npz")))
    with Pool(workers) as pool:
        rows = [r for r in pool.map(clip_facts, files, chunksize=8) if r]
    cat = {}
    with open(catalog) as f:
        for line in f:
            c = json.loads(line)
            cat[c["uid"].replace("/", "__")] = c
    tiers = collections.Counter()
    keep = []
    for r in rows:
        if r["rigid_err_m"] > RIGID_TOL:
            tiers["not one rigid slider"] += 1
        elif r["travel_m"] < min_travel or max([t for _, t in r["windows"]] or [0]) < min_window_travel:
            tiers["press"] += 1
        else:
            r["cat"] = cat[r["folder"]]
            r["group"] = "%s/%s" % (r["source"], r["cat"]["source_label"])
            keep.append(r)
    tiers["slide"] = len(keep)
    keys = [r["key"] for r in keep]
    assert len(set(keys)) == len(keys), "one clip per object expected"
    return sorted(keep, key=lambda r: r["rel"]), dict(tiers), len(rows)


# ------------------------------------------------------------------ shapes
def aligned(points):
    '''Points in their principal axes (largest spread first, signs by the third moment), centred on the box.'''
    c = points - points.mean(0)
    w, U = np.linalg.eigh(np.cov(c.T))
    y = c @ U[:, ::-1]
    s = np.sign((y ** 3).sum(0))
    y = y * np.where(s == 0, 1, s)
    return y - (y.max(0) + y.min(0)) / 2


def slider_points(a):
    npz, key = a
    import zlib
    import trimesh
    from hoi_gen.assets.urdf import load_object
    obj = load_object(str(np.load(npz, allow_pickle=True)["object_urdf"]))
    mesh = obj.posed_mesh(obj.zero_qpos())
    pts, _ = trimesh.sample.sample_surface(mesh, SHAPE_POINTS, seed=zlib.crc32(key.encode()))
    return aligned(np.asarray(pts, np.float64))


def hinge_points(raw_dir, key):
    return aligned(np.load(os.path.join(raw_dir, "meta", "object_vtemplates", key, "template.npz"))["verts"]
                   .astype(np.float64))


# ------------------------------------------------------------------ the hinge split
def hinge_context(raw_dir, hinge_split, catalog):
    '''Hinge clips (export.py's clips.jsonl) with their generator group, type and hinge-split set.'''
    cat = {}
    with open(catalog) as f:
        for line in f:
            c = json.loads(line)
            cat[c["uid"].replace("/", "__")] = c
    sp = hu.load_object_split(hinge_split)
    where = {rel.split("/")[0]: "train" for rel in sp["train"]}
    where.update({rel.split("/")[0]: o["set"] for rel, o in sp["test_objects"].items()})
    rows = []
    with open(os.path.join(raw_dir, "clips.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            c = cat[r["folder"]]
            rows.append({"key": r["key"], "group": "%s/%s" % (r["subject"], c["source_label"]), "type": c["type"],
                         "family": c["family"], "set": where[r["key"]]})
    return rows, set(sp["families"])


# ------------------------------------------------------------------ the split
def units_of(rows, dups):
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
    return {min(ks): sorted(ks) for ks in units.values()}  # named by their first key: stable across runs


def forced_reasons(r, hinge_rows, hinge_families):
    hinge_test_groups = {h["group"] for h in hinge_rows if h["set"] != "train"}
    out = []
    if r["cat"]["family"] in hinge_families:
        out.append("hinge split held-out family %s" % r["cat"]["family"])
    if r["group"] in hinge_test_groups:
        out.append("generator group %s has hinge test objects" % r["group"])
    return out


def assign(rows, units, hinge_rows, hinge_families, test_frac, type_frac, max_type_unit, seed):
    '''key -> "train" / "hinge_split" / "held_out_group" / "held_out_type" (see the module doc).'''
    by = {r["key"]: r for r in rows}
    size = {u: len(ks) for u, ks in units.items()}
    where = {u: "hinge_split" for u, ks in units.items() if any(forced_reasons(by[k], hinge_rows, hinge_families)
                                                                 for k in ks)}
    type_of = {u: collections.Counter(by[k]["cat"]["type"] for k in ks).most_common(1)[0][0] for u, ks in units.items()}
    by_type = collections.defaultdict(list)
    for u in sorted(units):
        if u not in where:
            by_type[type_of[u]].append(u)
    rng = random.Random(seed)
    for t in sorted(by_type):
        us = list(by_type[t])
        if len(us) < 2:
            continue
        n_type = sum(size[u] for u in us)
        rng.shuffle(us)
        cap = max(type_frac * n_type, min(size[u] for u in us))
        held = 0
        for u in sorted(us, key=lambda u: size[u]):
            left = [x for x in us if x not in where and x != u]
            if not left or sum(size[x] for x in left) * 2 < n_type or held + size[u] > cap:
                continue
            where[u] = "held_out_group"
            held += size[u]
    singles = [us[0] for t, us in sorted(by_type.items()) if len(us) == 1 and size[us[0]] <= max_type_unit]
    rng.shuffle(singles)
    target = test_frac * len(rows)
    for u in singles:
        if sum(size[x] for x in where) >= target:
            break
        where[u] = "held_out_type"
    return {k: where.get(u, "train") for u, ks in units.items() for k in ks}


def problems(split_of, rows, units, hinge_rows, hinge_families):
    by = {r["key"]: r for r in rows}
    out = []
    for u, ks in units.items():
        s = {split_of[k] == "train" for k in ks}
        if len(s) > 1:
            out.append("unit %s (groups %s) straddles train and test" % (u, sorted({by[k]["group"] for k in ks})))
    for k in sorted(split_of):
        if split_of[k] == "train" and forced_reasons(by[k], hinge_rows, hinge_families):
            out.append("%s is in train: %s" % (k, "; ".join(forced_reasons(by[k], hinge_rows, hinge_families))))
    for t in sorted({by[k]["cat"]["type"] for k in split_of if split_of[k] == "held_out_group"}):
        n = [split_of[k] for k in split_of if by[k]["cat"]["type"] == t]
        if n.count("train") * 2 < len(n):
            out.append("type %s keeps %d of %d objects in train" % (t, n.count("train"), len(n)))
    return out


def make(args):
    rows, tiers, n_single = select(args.mano_dir, args.catalog, args.min_travel, args.min_window_travel, args.workers)
    by = {r["key"]: r for r in rows}
    print("%d single-prismatic clips: %s; %d generator groups" % (n_single, tiers, len({r["group"] for r in rows})),
          flush=True)
    hinge_rows, hinge_families = hinge_context(args.raw_dir, args.hinge_split, args.catalog)
    with Pool(args.workers) as pool:
        pts = pool.map(slider_points, [(r["npz"], r["key"]) for r in rows])
    slider_pts = dict(zip([r["key"] for r in rows], pts))
    shapes = Shapes(None, rows, points=slider_pts)
    dups = shapes.near_duplicates(args.dup_rel)
    units = units_of(rows, dups)
    merged = [ks for ks in units.values() if len({by[k]["group"] for k in ks}) > 1]
    split_of = assign(rows, units, hinge_rows, hinge_families, args.test_frac, args.type_frac, args.max_type_unit,
                      args.seed)
    bad = problems(split_of, rows, units, hinge_rows, hinge_families)
    if bad:
        sys.exit("the split breaks the rules:\n  " + "\n  ".join(bad[:20]))

    train_keys = sorted(k for k in split_of if split_of[k] == "train")
    train_types = collections.Counter(by[k]["cat"]["type"] for k in train_keys)
    hinge_by = {h["key"]: h for h in hinge_rows}
    hinge_types = collections.Counter(h["type"] for h in hinge_rows)
    hinge_groups = collections.defaultdict(collections.Counter)
    for h in hinge_rows:
        hinge_groups[h["group"]][h["set"]] += 1
    both = Shapes(None, rows + hinge_rows,
                  points={**slider_pts, **{h["key"]: hinge_points(args.raw_dir, h["key"]) for h in hinge_rows}})
    test = {}
    for k in sorted(k for k in split_of if split_of[k] != "train"):
        r = by[k]
        chosen = sorted(sorted([w for w in r["windows"] if w[1] >= args.min_window_travel],
                               key=lambda w: (-w[1], w[0]))[:args.win])
        near_rel, near_key = shapes.nearest(k, train_keys)
        hrel, hkey = both.nearest(k, [h["key"] for h in hinge_rows])
        test[r["rel"]] = {
            "set": "test", "held_out_by": split_of[k], "key": k, "type": r["cat"]["type"],
            "family": r["cat"]["family"], "domain": r["cat"]["domain"], "source": r["source"], "group": r["group"],
            "joint_type": "prismatic", "joint": r["joint"], "axis": r["axis"], "travel_cm": round(100 * r["travel_m"], 2),
            "windows": [s for s, _ in chosen], "travel_window_cm": [round(100 * t, 2) for _, t in chosen],
            "type_in_train": train_types[r["cat"]["type"]], "type_hinge_clips": hinge_types[r["cat"]["type"]],
            "group_hinge_clips": dict(hinge_groups.get(r["group"], {})),
            "reasons": forced_reasons(r, hinge_rows, hinge_families),
            "nearest_train": near_key, "nearest_train_chamfer_rel": round(near_rel, 4),
            "nearest_hinge": hkey, "nearest_hinge_set": hinge_by[hkey]["set"],
            "nearest_hinge_chamfer_rel": round(hrel, 4)}
    tests = list(test.values())
    counts = {"selected": tiers, "single_prismatic_clips": n_single,
              "train": {"objects": len(train_keys), "types": len(train_types),
                        "families": len({by[k]["cat"]["family"] for k in train_keys})},
              "test": {"objects": len(tests), "types": len({o["type"] for o in tests}),
                       "families": len({o["family"] for o in tests}),
                       "windows": sum(len(o["windows"]) for o in tests),
                       "held_out_by": dict(collections.Counter(o["held_out_by"] for o in tests)),
                       "type_in_train": sum(o["type_in_train"] > 0 for o in tests),
                       "type_has_hinge_clips": sum(o["type_hinge_clips"] > 0 for o in tests),
                       "group_has_hinge_train_clips": sum(o["group_hinge_clips"].get("train", 0) > 0 for o in tests),
                       "axis": dict(collections.Counter(o["axis"] for o in tests)),
                       "nearest_train_chamfer_rel": {
                           "min": min(o["nearest_train_chamfer_rel"] for o in tests),
                           "median": float(np.median([o["nearest_train_chamfer_rel"] for o in tests]))},
                       "nearest_hinge_chamfer_rel": {
                           "min": min(o["nearest_hinge_chamfer_rel"] for o in tests),
                           "median": float(np.median([o["nearest_hinge_chamfer_rel"] for o in tests]))}}}
    out = {"rule": "preprocess/hoigen/prismatic_split.py (module doc): slider clips; whole generator groups (merged "
                   "by near-identical shape); compatible with the hinge split; held-out groups of known slider types "
                   "+ whole slider types; chosen test windows per test object",
           "args": {k: v for k, v in vars(args).items() if k not in ("cmd", "workers")},
           "counts": counts, "merged_by_shape": merged,
           "near_duplicate_pairs": [[a, b, round(rel, 4)] for a, b, rel in dups],
           "train": sorted(by[k]["rel"] for k in train_keys), "test": sorted(test), "test_objects": test,
           "clips": {r["rel"]: {"folder": r["folder"], "npz": r["npz"], "crop": r.get("crop")} for r in rows}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(counts, indent=1))
    print("wrote", args.out)


def check(args):
    rows, tiers, _ = select(args.mano_dir, args.catalog, args.min_travel, args.min_window_travel, args.workers)
    by_rel = {r["rel"]: r for r in rows}
    sp = hu.load_object_split(args.split)
    a = sp["args"]
    bad = []
    if (a["min_travel"], a["min_window_travel"]) != (args.min_travel, args.min_window_travel):
        bad.append("the file was made with other selection thresholds: %s" % a)
    train, test = set(sp["train"]), set(sp["test"])
    bad += ["in train and test: %s" % sorted(train & test)[:5]] if train & test else []
    bad += ["not a usable slider clip now: %s" % sorted((train | test) - set(by_rel))[:5]] if (train | test) - set(by_rel) else []
    bad += ["usable clips in neither split: %s" % sorted(set(by_rel) - train - test)[:5]] if set(by_rel) - train - test else []
    if set(sp["test_objects"]) != test or set(sp["clips"]) != train | test:
        bad.append("test_objects or clips differ from the lists")
    if not bad:
        rows_in = [by_rel[rel] for rel in sorted(train | test)]
        hinge_rows, hinge_families = hinge_context(args.raw_dir, args.hinge_split, args.catalog)
        units = units_of(rows_in, [(x, y, r) for x, y, r in sp["near_duplicate_pairs"]])
        split_of = {by_rel[rel]["key"]: "train" for rel in train}
        split_of.update({by_rel[rel]["key"]: sp["test_objects"][rel]["held_out_by"] for rel in test})
        bad += problems(split_of, rows_in, units, hinge_rows, hinge_families)
        for rel in sorted(test):
            o, r = sp["test_objects"][rel], by_rel[rel]
            travel = dict(map(tuple, r["windows"]))
            if not o["windows"] or any(s not in travel or travel[s] < args.min_window_travel for s in o["windows"]):
                bad.append("%s: windows %s are not test windows moving >= %g m" % (rel, o["windows"],
                                                                                  args.min_window_travel))
            if sp["clips"][rel]["crop"] != r["crop"]:
                bad.append("%s: crop %s, now %s" % (rel, sp["clips"][rel]["crop"], r["crop"]))
    if bad:
        sys.exit("FAILED\n  " + "\n  ".join(bad[:30]))
    print("ok: %d train / %d test objects (%s), %d test windows; selection %s"
          % (len(train), len(test), dict(collections.Counter(o["held_out_by"] for o in sp["test_objects"].values())),
             sum(len(o["windows"]) for o in sp["test_objects"].values()), tiers))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["make", "check"])
    p.add_argument("--mano_dir", default="/data/lishiqi/art/hoi_gen/_DATA/hoi_gen_motion_data_mano")
    p.add_argument("--catalog", default="/data/lishiqi/art/hoi_gen/_DATA/catalog.jsonl", help="hoi_gen catalog")
    p.add_argument("--raw_dir", default="data/hoigen_raw", help="export.py output: the hinge clips and templates")
    p.add_argument("--hinge_split", default=os.path.join(HERE, "splits", "objects.json"),
                   help="object_split.py's split of the hinge clips, kept compatible")
    p.add_argument("--out", default=os.path.join(HERE, "splits", "prismatic_objects.json"), help="make: the split file")
    p.add_argument("--split", default=os.path.join(HERE, "splits", "prismatic_objects.json"), help="check: the file")
    p.add_argument("--min_travel", type=float, default=hu.SLIDE_MIN_TRAVEL, help="m: slider travel over the clip "
                   "(export.py --joint_type prismatic uses hoigen_utils.SLIDE_MIN_TRAVEL)")
    p.add_argument("--min_window_travel", type=float, default=hu.SLIDE_MIN_WINDOW_TRAVEL,
                   help="m: slider travel within a test window (export.py: SLIDE_MIN_WINDOW_TRAVEL)")
    p.add_argument("--test_frac", type=float, default=0.25, help="share of the objects in the test set")
    p.add_argument("--type_frac", type=float, default=0.5, help="held_out_group: share of a type held out")
    p.add_argument("--max_type_unit", type=int, default=6, help="held_out_type: largest unit held out whole")
    p.add_argument("--win", type=int, default=1, help="test windows per test object")
    p.add_argument("--dup_rel", type=float, default=0.01, help="near-identical shapes: Chamfer / bbox diagonal below this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    make(args) if args.cmd == "make" else check(args)


if __name__ == "__main__":
    main()
