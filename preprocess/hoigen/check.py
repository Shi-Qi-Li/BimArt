'''
Checks for the hoi_gen -> BimArt conversion. Run in `bimart_env` from the BimArt root.

    python preprocess/hoigen/check.py --arctic box/s01/box_grab_01 laptop/s10/laptop_use_01
        features.py's feature code on ARCTIC raw data vs BimArt's own output in data/arctic_processed_data
    python preprocess/hoigen/check.py --base_dir data/hoigen_processed_data [--max_seqs 200]
        the converted data: windows obey the crop and the no-hand rule, samples have the keys, shapes and dtypes
        of BimArt's ARCTIC samples, the mesh dict is consistent, and attached hands touch the object in the features
        (without a test split, the test-mode checks use train sequences)
    python preprocess/hoigen/check.py --frames [--raw_dir data/hoigen_raw] [--arctic_dir data/arctic_processed_data_gravity]
        the gravity template frame as the stored states show it: world up / the person's side at rest
    python preprocess/hoigen/check.py --opening [--raw_dir data/hoigen_raw]
        which way the exported objects open, re-measured on the stored templates: a positive angle opens flat hinges and
        angle 0 is their closed side, whatever pose the clip starts in; with --template_frame arctic_original, the
        objects ARCTIC also has lie on the same side of the hinge as ARCTIC's
    python preprocess/hoigen/check.py --mixed preprocess/hoigen/configs/train_contact_mixed.yaml preprocess/hoigen/configs/train_motion_mixed.yaml
        the hoi_gen + ARCTIC training datasets: window counts, merged mesh dict, samples equal to their parts' own
'''
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.append(p)
import hoigen_utils as hu  # noqa: E402

FAILS = []


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        FAILS.append(msg)


# ------------------------------------------------------------------- ARCTIC
def arctic(seqs, device):
    import json
    from preprocess.hoigen import features as F
    from utils import data_util
    layer = F.create_mano_layer(device)
    hand_index = np.load("assets/part_fps_hand_index_100.npy").astype(np.int32)
    bps = np.load("assets/bps_normalized_part_based.npy")
    unit = data_util.load_unit_mesh_dict()
    for rel in seqs:
        cat, subject, seq = rel.split("/")
        raw = data_util.load_mesh_dict("data/arctic_raw/", [cat])[cat]
        with open("data/arctic_raw/meta/object_vtemplates/%s/parts.json" % cat) as f:
            assert np.array_equal(np.array(json.load(f)), unit[cat]["parts"])
        state = np.load("data/arctic_raw/raw_seqs/%s/%s.object.npy" % (subject, seq), allow_pickle=True)
        mano = np.load("data/arctic_raw/raw_seqs/%s/%s.mano.npy" % (subject, seq), allow_pickle=True).item()
        hand, obj, _, _ = F.features(mano, state, raw["verts"], raw["parts"], unit[cat]["verts"], len(raw["verts"]),
                                     layer, hand_index, bps, device, cat)
        ref_h = np.load("data/arctic_processed_data/%s/%s/%s_processed_hand_features.npy" % (cat, subject, seq),
                        allow_pickle=True).item()
        ref_o = np.load("data/arctic_processed_data/%s/%s/%s_processed_obj_features.npy" % (cat, subject, seq),
                        allow_pickle=True).item()
        check(sorted(hand) == sorted(ref_h) and sorted(obj) == sorted(ref_o), "%s: same keys" % rel)
        worst = []
        for mine, ref in ((hand, ref_h), (obj, ref_o)):
            for k in ref:
                if k in ("category", "mano_dict", "contact_dict"):
                    continue
                same_dtype = mine[k].dtype == ref[k].dtype and mine[k].shape == ref[k].shape
                check(same_dtype, "%s: %s shape %s dtype %s" % (rel, k, ref[k].shape, ref[k].dtype))
                if np.issubdtype(ref[k].dtype, np.integer):
                    worst.append((k, float((mine[k] != ref[k]).mean()), "share of indices that differ"))
                elif k == "dirvec":
                    # nearest object vertex: a hand point equally far from two vertices may pick either one when its
                    # position differs by float rounding (BimArt ran MANO on the GPU); the distance must agree
                    a, b = mine[k].reshape(-1, 3), ref[k].reshape(-1, 3)
                    flips = int((np.abs(a - b).max(1) > 1e-5).sum())
                    worst.append(("dirvec length", float(np.abs(np.linalg.norm(a, axis=1) - np.linalg.norm(b, axis=1)).max()),
                                  "max abs diff"))
                    worst.append(("dirvec", flips, "nearest-vertex ties flipped"))
                else:
                    worst.append((k, float(np.abs(mine[k] - ref[k]).max()), "max abs diff"))
        for s in ("left", "right"):
            d = np.abs(obj["contact_dict"][s]["dist"] - ref_o["contact_dict"][s]["dist"]).max()
            worst.append(("contact %s dist" % s, float(d), "max abs diff"))
            worst.append(("mano root %s" % s, float(np.abs(hand["mano_dict"][s]["root"] - ref_h["mano_dict"][s]["root"]).max()),
                          "max abs diff"))
        for k, v, what in worst:
            print("      %-32s %-30s %.3g" % (k, what, v))
        floats = [v for k, v, what in worst if what == "max abs diff"]
        # BimArt ran MANO on the GPU, this on the CPU: float32 rounding only
        check(max(floats) < 1e-5, "%s: float features within 1e-5 of BimArt's (max %.2g)" % (rel, max(floats)))
        bps_diff = [v for k, v, what in worst if k == "obj_cano_bps_inds"][0]
        check(bps_diff == 0, "%s: BPS indices identical" % rel)


# ------------------------------------------------------------------ hoi_gen
def arctic_reference_samples():
    '''One ARCTIC motion and contact sample, built by BimArt's own dataset code, for keys/shapes/dtypes.'''
    from dataset.contact_data import ObjectContactData
    from dataset.motion_data import MotionDataset
    from utils import data_util
    rel = "box/s01/box_grab_01"
    h = np.load("data/arctic_processed_data/%s_processed_hand_features.npy" % rel, allow_pickle=True).item()
    o = np.load("data/arctic_processed_data/%s_processed_obj_features.npy" % rel, allow_pickle=True).item()
    md = MotionDataset.__new__(MotionDataset)
    md.cfg = {"data": {"num_bps_points": 512}}
    md.return_aux_info, md.bps_feature_dim, md.num_bps_points = True, 3, 1024
    md.mesh_dict = data_util.load_unit_mesh_dict()
    cd = ObjectContactData.__new__(ObjectContactData)
    cd.process_data_all, cd.mesh_dict, cd.pred_horizon, cd.split, cd.return_aux_info = [o], md.mesh_dict, 64, "test", True
    return md.subsample(100, 164, rel, h, o), cd.subsample(0, 100, rel)


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def hoigen(base_dir, max_seqs, seed):
    import torch
    from preprocess.hoigen import data as D
    split = hu.load_split(base_dir)
    rng = np.random.default_rng(seed)
    sub = {}
    for s in ("train", "test"):
        items = split[s]
        sub[s] = sorted(rng.choice(items, min(max_seqs, len(items)), replace=False).tolist()) if max_seqs else items
    print("checking %d train + %d test sequences (of %d + %d)" % (len(sub["train"]), len(sub["test"]),
                                                                    len(split["train"]), len(split["test"])))
    if not sub["test"]:
        # no held-out set: the test-mode checks (non-overlapping windows, auxiliary outputs) run on train sequences
        sub["test"] = sub["train"][:50]
        print("no test sequences: test-mode checks use %d of the train sequences" % len(sub["test"]))
    hu_load = hu.load_split
    hu.load_split = lambda b: dict(split, **sub)  # the datasets read the split through hoigen_utils
    try:
        cfg = {"data": {"base_dir": base_dir, "pred_horizon": 64, "base_frame": 100, "end_frame": None,
                        "bps_feature_dim": 3, "num_bps_points": 512,
                        "hand_index_path": "assets/part_fps_hand_index_100.npy"}}
        mtrain = D.HoiGenMotionDataset(cfg, "train", return_aux_info=False)
        mtest = D.HoiGenMotionDataset(cfg, "test", return_aux_info=True)
        ctrain = D.HoiGenContactData(split="train", base_dir=base_dir, pred_horizon=64)
        ctest = D.HoiGenContactData(split="test", base_dir=base_dir, pred_horizon=64, return_aux_info=True)
    finally:
        hu.load_split = hu_load

    # windows
    for ds, name in ((mtrain, "train"), (mtest, "test")):
        bad_range, bad_hand, per_file = 0, 0, {}
        for ix in ds.indices:
            hs = ds.process_data_all[ix["file_idx"]]["hand_state"]
            s = ix["subsequence_idx"]
            bad_range += not (1 <= s and s + 64 <= len(hs))
            bad_hand += (~hu.held_mask(hs[s:s + 64])).sum() > 32
            per_file.setdefault(ix["file_idx"], []).append(s)
        check(bad_range == 0, "%s windows lie in the saved frames and start at >= 1 (%d windows)" % (name, len(ds.indices)))
        check(bad_hand == 0, "%s windows: no more than half of the frames without an attached hand" % name)
        if name == "test":
            overlap = sum(np.any(np.diff(sorted(v)) < 64) for v in per_file.values())
            check(overlap == 0, "test windows do not overlap")
        else:
            # train keeps every start the rule allows
            missing = 0
            for fi, v in per_file.items():
                missing += len(hu.window_starts(ds.process_data_all[fi]["hand_state"])) != len(v)
            check(missing == 0, "train keeps every allowed start")
    # crop: the saved frames are the hold span plus the margin (unless cut by the clip's ends)
    bad = 0
    for pdata in mtrain.process_data_all:
        held = hu.held_mask(pdata["hand_state"])
        idx = np.where(held)[0]
        off, L = pdata["frame_offset"], len(held)
        ok_start = idx[0] - 1 == hu.MARGIN or (off == 0 and idx[0] - 1 < hu.MARGIN)
        ok_end = L - 1 - idx[-1] == hu.MARGIN or (off + L == 360 and L - 1 - idx[-1] < hu.MARGIN)
        bad += not (ok_start and ok_end)
    check(bad == 0, "saved frames = reference frame + %d frames before the first hold ... %d after the last hold"
          % (hu.MARGIN, hu.MARGIN))

    # samples vs ARCTIC
    ref_m, ref_c = arctic_reference_samples()
    for mine, ref, name in ((mtest[0], ref_m, "motion"), (ctest[0], ref_c, "contact")):
        fm, fr = flat(mine), flat(ref)
        check(sorted(fm) == sorted(fr), "%s sample has ARCTIC's keys" % name)
        diff = [k for k in fr if isinstance(fr[k], np.ndarray) and k in fm and k != "viz.mano_dict.left.fitting_err"
                and (np.shape(fm[k]) != np.shape(fr[k]) or np.asarray(fm[k]).dtype != fr[k].dtype)]
        check(not diff, "%s sample arrays have ARCTIC's shapes and dtypes%s" % (name, (": " + str(diff)) if diff else ""))
    batch = torch.utils.data.default_collate([mtrain[i] for i in range(4)])
    check(batch["action"].shape == (4, 64, 1200) and batch["obs"]["object"].shape == (4, 64, 3072)
          and batch["obs"]["contact_points"].shape == (4, 64, 2048) and batch["obs"]["global_states"].shape == (4, 64, 7),
          "a collated train batch has BimArt's shapes")

    # mesh dict
    md = mtrain.mesh_dict
    bad = []
    for key in {p["category"] for p in mtrain.process_data_all + mtest.process_data_all}:
        e = md[key]
        n = e["num_feature_verts"]
        if e.get("joint_type") == "prismatic":  # sliders: 0.85 over the whole travel (features.unit_entry)
            radius = hu.slide_radius(e["verts"], e["parts"], *(np.array(e["slide_range"]) * e["scale"]))
        else:
            radius = np.linalg.norm(e["verts"], axis=1).max()
        ok = (len(e["parts"]) == len(e["verts"]) == n and e["faces"].min() >= 0 and e["faces"].max() < n
              and abs(radius - 0.85) < 1e-9 and set(np.unique(e["parts"])) == {0, 1}
              and (e["parts"][e["faces"]] == e["parts"][e["faces"][:, :1]]).all())
        bad += [key] if not ok else []
    check(not bad, "mesh dict: one part per vertex, faces on the samples and within one part, max radius 0.85"
          + (" (sliders: over their travel)" if any(md[k].get("joint_type") == "prismatic" for k in md) else ""))
    far = max(float(np.linalg.norm(o["obj_cano_verts_dense"], axis=2).max()) for o in mtrain.obj_process_data_all)
    check(far <= 0.85 + 1e-6, "the posed unit-sphere template stays within radius 0.85 in every frame (max %.4f)" % far)
    inds_ok = all((o["obj_cano_bps_inds"] < md[o["category"]]["num_feature_verts"]).all() for o in mtrain.obj_process_data_all)
    check(inds_ok, "BPS indices point at surface samples")

    # attached hands touch the object (contact distance at the object's surface samples)
    near = {True: [], False: []}
    for h, o in zip(mtrain.process_data_all, mtrain.obj_process_data_all):
        for k, side in enumerate(("left", "right")):
            d = o["contact_dict"][side]["dist"].min(1)
            att = h["hand_state"][:, k] == hu.ATTACHED
            near[True].append(d[att])
            near[False].append(d[~att])
    on, off = np.concatenate(near[True]), np.concatenate(near[False])
    print("      hand-object distance (nearest surface sample to any MANO vertex), mm:")
    print("      attached frames  p50 %.1f  p90 %.1f  p99 %.1f" % tuple(1000 * np.percentile(on, [50, 90, 99])))
    print("      other frames     p50 %.1f  p90 %.1f" % tuple(1000 * np.percentile(off, [50, 90])))
    check(np.percentile(on, 90) < 0.01, "attached hands are within 1 cm of a surface sample in 90% of frames")


# ------------------------------------------------------------- hoi_gen + ARCTIC
def mixed(contact_cfg_path, motion_cfg_path):
    '''The mixed datasets (data.py's MixedContactData / MixedMotionDataset), built through install_mixed() as the
    *_mixed training modes build them: window counts against each part's own rule, every window's object in the
    merged mesh dict, mixed samples equal to the same window built from its own file alone, and formats.'''
    import torch
    from torch.utils.data import DataLoader, default_collate
    from preprocess.hoigen import data
    from contact_prior import contact_prior_util
    from dataset import motion_data
    from utils import yaml_util
    import json
    for label, cfg_path in (("contact", contact_cfg_path), ("motion", motion_cfg_path)):
        if not cfg_path:
            continue
        cfg = yaml_util.load_yaml(cfg_path)
        data.install_mixed(cfg)
        dcfg = cfg if label == "contact" else cfg["data"]
        hoi_dir, arc_dir = dcfg["base_dir"], dcfg["arctic_base_dir"]
        ph = dcfg["pred_horizon"]
        if label == "contact":
            ds = contact_prior_util.load_contact_dataset(cfg)
            datas = [ds.process_data_all]
        else:
            ds = motion_data.MotionDataset(cfg, split="train", return_aux_info=False)
            datas = [ds.process_data_all, ds.obj_process_data_all]
        # expected windows: hoi_gen by its hold-span rule, ARCTIC by BimArt's (split and base_frame)
        # (hoi_gen: hand_state from the exported raw clips; ARCTIC: sequence lengths from its raw data)
        raw = {json.loads(l)["seq"]: json.loads(l) for l in open(os.path.join("data/hoigen_raw", "clips.jsonl"))}
        exp_h = sum(len(hu.split_windows(np.load(os.path.join("data/hoigen_raw/raw_seqs", raw[rel.split("/")[-1]]["subject"],
                                                              rel.split("/")[-1] + ".hand_state.npy")),
                                         "train", ph, dcfg.get("max_no_hand_frac", hu.MAX_NO_HAND_FRAC)))
                    for rel in hu.load_split(hoi_dir)["train"])
        lens = [len(np.load(os.path.join("data/arctic_raw/raw_seqs", f.split("/")[-2],
                                         os.path.basename(f)[:-len("_processed_obj_features.npy")] + ".object.npy"), allow_pickle=True))
                for f in hu.arctic_split_files(arc_dir, "train", "obj")]
        exp_a = sum(len(hu.arctic_train_starts(T, ph)) for T in lens)
        print("      %s: hoi_gen %d + ARCTIC %d windows, %d sequences" % (label, ds.mix["hoi_gen"], ds.mix["arctic"], len(datas[0])))
        check(ds.mix["arctic"] == exp_a, "%s: ARCTIC windows = BimArt's rule on its %d training sequences (%d)" % (label, len(lens), exp_a))
        check(ds.mix["hoi_gen"] == exp_h, "%s: hoi_gen windows = the hold-span rule on the exported clips (%d)" % (label, exp_h))
        check(len(ds) == ds.mix["hoi_gen"] + ds.mix["arctic"] and all(0 <= ix["file_idx"] < len(datas[0]) for ix in ds.indices),
              "%s: one index per window, all pointing at loaded sequences" % label)
        check(all(d["category"] in ds.mesh_dict for d in datas[0]), "%s: every sequence's object is in the merged mesh dict" % label)
        # one window of each part, rebuilt from its own file alone with that part's own class
        rng = np.random.default_rng(0)
        is_arc = np.array([datas[0][ix["file_idx"]]["category"] in hu.ARCTIC_CATEGORIES for ix in ds.indices])
        samples = {}
        for part, pool in (("hoi_gen", np.where(~is_arc)[0]), ("ARCTIC", np.where(is_arc)[0])):
            for k in rng.choice(pool, 3, replace=False):
                ix = ds.indices[k]
                got = ds[k]
                base = arc_dir if part == "ARCTIC" else hoi_dir
                cat = datas[0][ix["file_idx"]]["category"]
                mesh = {cat: data.load_arctic_mesh_dict(base)[cat]}
                if label == "contact":
                    one = (data.ArcticFrameContactData if part == "ARCTIC" else data.HoiGenContactData).__new__(
                        data.ArcticFrameContactData if part == "ARCTIC" else data.HoiGenContactData)
                    one.process_data_all, one.mesh_dict, one.pred_horizon, one.split, one.return_aux_info = (
                        [datas[0][ix["file_idx"]]], mesh, ph, "train", False)
                    ref = one.subsample(0, ix["subsequence_idx"], "x")
                    pairs = [("action", got["action"], ref["action"])] + [(q, got["obs"][q], ref["obs"][q]) for q in ref["obs"]]
                else:
                    one = data.HoiGenMotionDataset.__new__(data.HoiGenMotionDataset)
                    one.cfg, one.return_aux_info, one.bps_feature_dim, one.num_bps_points, one.mesh_dict = cfg, False, 3, 1024, mesh
                    s0 = ix["subsequence_idx"]
                    ref = one.subsample(s0, s0 + ph, "x", datas[0][ix["file_idx"]], datas[1][ix["file_idx"]])
                    pairs = [("action", got["action"], ref["action"])] + [(q, got["obs"][q], ref["obs"][q]) for q in ref["obs"]]
                same = all(np.array_equal(np.asarray(a), np.asarray(b)) for _, a, b in pairs)
                check(same, "%s: %s window %s/%d equals the window built from its own data" % (label, part, cat, ix["subsequence_idx"]))
                samples[part] = got
        shapes = lambda d: {k: (np.shape(v), np.asarray(v).dtype) for k, v in d.items() if not isinstance(v, (dict, str))}
        sub = "obs"
        check(shapes(samples["hoi_gen"]) == shapes(samples["ARCTIC"]) and shapes(samples["hoi_gen"][sub]) == shapes(samples["ARCTIC"][sub]),
              "%s: hoi_gen and ARCTIC samples have the same keys, shapes and dtypes" % label)
        b = default_collate([samples["hoi_gen"], samples["ARCTIC"]])
        check(all(torch.isfinite(v).all() for v in b[sub].values()), "%s: a collated mixed batch is finite" % label)
        dl = DataLoader(ds, batch_size=200, shuffle=True, num_workers=4, drop_last=True)
        it = iter(dl)
        n = sum(next(it)["action"].shape[0] for _ in range(3))
        check(n == 600, "%s: DataLoader yields batches of 200 (3 batches)" % label)
        del ds, datas


# ------------------------------------------------------------- template frames
def frame_angles(rotvec, hinge):
    '''Where world up and the object -> person direction land in the template frame, for an object at rest with
    world rotation rotvec (ARCTIC's world: up +z, person +y). Returns the angle (deg) between the direction the
    gravity rule fixes and its target: horizontal hinge up vs +y; vertical hinge up vs +z and person vs +x.'''
    from scipy.spatial.transform import Rotation as Rot
    Rg = Rot.from_rotvec(rotvec).as_matrix()
    up, tow = Rg.T @ np.array([0.0, 0.0, 1.0]), Rg.T @ np.array([0.0, 1.0, 0.0])
    ang = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    if hinge == "horizontal":
        return {"up_vs_+y": ang(up, np.array([0.0, 1.0, 0.0]))}
    t = tow - tow[2] * np.array([0.0, 0.0, 1.0])
    return {"up_vs_+z": ang(up, np.array([0.0, 0.0, 1.0])), "person_vs_+x": ang(t, np.array([1.0, 0.0, 0.0]))}


def frames(raw_dir, arctic_dir):
    '''The gravity rule as the data shows it, from the stored object states (not from the rule's code): at each
    sequence's first frame (object at rest), world up / the person's side in the template frame.'''
    import glob
    import json
    print("template frames at rest (first saved frame), angle to the rule's target axis, deg:")
    rows = {}
    if raw_dir:
        with open(os.path.join(raw_dir, "clips.jsonl")) as f:
            clips = [json.loads(l) for l in f]
        rules = sorted({c["template_frame"]["rule"] for c in clips})
        check(rules == ["gravity"], "hoi_gen clips use the gravity rule (%s)" % rules)
        for c in clips:
            st = np.load(os.path.join(raw_dir, "raw_seqs", c["subject"], c["seq"] + ".object.npy"))
            rows.setdefault(("hoi_gen", c["template_frame"]["hinge"]), []).append(frame_angles(st[0, 1:4], c["template_frame"]["hinge"]))
        cos = np.abs([c["template_frame"]["hinge_up_cos"] for c in clips])
        print("      hoi_gen hinges: %d vertical, %d horizontal; %d within 15 deg of the 45 deg split"
              % ((cos >= hu.VERTICAL_COS).sum(), (cos < hu.VERTICAL_COS).sum(), ((cos > 0.5) & (cos < 0.866)).sum()))
    if arctic_dir:
        with open(os.path.join(arctic_dir, "arctic_frames.json")) as f:
            objs = json.load(f)["objects"]
        for cat, info in objs.items():
            for fp in sorted(glob.glob(os.path.join(arctic_dir, cat, "*", "*_processed_obj_features.npy"))):
                o = np.load(fp, allow_pickle=True).item()
                rows.setdefault(("ARCTIC " + cat, info["hinge"]), []).append(frame_angles(o["obj_world_state"][0, 1:4], info["hinge"]))
    for (name, hinge), rs in sorted(rows.items()):
        for k in rs[0]:
            v = np.array([r[k] for r in rs])
            print("      %-24s %-10s %4d seqs  %-13s median %5.1f  p90 %5.1f  max %5.1f" % (
                name, hinge, len(v), k, np.median(v), np.percentile(v, 90), v.max()))
    up = np.concatenate([[r[k] for r in rs for k in r if k.startswith("up")] for rs in rows.values()])
    check(np.percentile(up, 90) < 5, "world up at rest within 5 deg of the rule's axis in 90%% of sequences (p90 %.1f)"
          % np.percentile(up, 90))


# ------------------------------------------------------------------- opening direction
def opening(raw_dir, arctic_raw):
    import json
    from utils import data_util
    with open(os.path.join(raw_dir, "clips.jsonl")) as f:
        clips = [json.loads(l) for l in f]
    agree, starts, low, sides, cache = [], [], [], {}, {}
    for c in clips:
        frame = c["template_frame"]
        if "opens" not in frame:
            check(False, "%s was exported before opening was read from the shape (2026-12-11): re-export" % raw_dir)
            return
        if frame["hinge"] != "horizontal" or not frame["opens"]:
            continue
        z = np.load(os.path.join(raw_dir, "meta/object_vtemplates", c["key"], "template.npz"))
        n = int(z["num_feature_verts"])
        v, part = z["verts"][:n].astype(np.float64), z["parts"][:n]
        st = np.load(os.path.join(raw_dir, "raw_seqs", c["subject"], c["seq"] + ".object.npy")).astype(np.float64)
        a = st[:, 0]
        # at least 40 deg apart and never past the closed side; BimArt turns the top part about -z by the angle
        lo, hi = max(a.min() - hu.OPEN_WIDEN, 0.0), a.max() + hu.OPEN_WIDEN
        agree.append(hu.opening_sign(v[part == 0], v[part == 1], np.array([0.0, 0.0, -1.0]), lo, hi)[1] > 0)
        starts.append(a[0] > a.mean())
        low.append(a.min())
        cat = frame.get("arctic_counterpart")
        if cat:
            if cat not in cache:
                m = data_util.load_mesh_dict(arctic_raw + "/", [cat])[cat]
                cache[cat] = np.asarray(m["verts"])[np.asarray(m["parts"]) == 1].mean(0)
            up = np.array(frame["up_template"])
            side = np.cross([0.0, 0.0, 1.0], up)                   # the horizontal direction across the hinge
            side /= np.linalg.norm(side)
            b = float(v[part == 1].mean(0) @ side)
            if abs(b) > 0.03:                                      # else the hinge is near the middle: no clear side
                sides.setdefault(cat, []).append(b * float(cache[cat] @ side) > 0)
    agree, starts = np.array(agree), np.array(starts)
    print("flat hinges with a closed side: %d of %d clips; %d start more open than their average angle"
          % (len(agree), len(clips), starts.sum()))
    check(agree.mean() > 0.97, "a positive angle opens them (%.1f%%; clips starting open %.1f%%, the others %.1f%%)"
          % (100 * agree.mean(), 100 * agree[starts].mean(), 100 * agree[~starts].mean()))
    check(min(low) > -0.05, "their angle counts from the closed side (lowest %.3f rad)" % min(low))
    for cat, s in sorted(sides.items()):
        check(np.mean(s) > 0.95, "%-10s on the same side of the hinge as ARCTIC's: %d of %d" % (cat, sum(s), len(s)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arctic", nargs="*", default=None, help="ARCTIC sequences <category>/<subject>/<sequence>")
    p.add_argument("--base_dir", default=None, help="converted hoi_gen data")
    p.add_argument("--max_seqs", type=int, default=200, help="sequences per split to load (0 = all)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", action="store_true",
                   help="the gravity template frame at rest, for --raw_dir (hoi_gen) and --arctic_dir (arctic_frame.py)")
    p.add_argument("--opening", action="store_true", help="the opening direction and closed side in --raw_dir")
    p.add_argument("--arctic_raw", default="data/arctic_raw", help="ARCTIC's raw data (for --opening)")
    p.add_argument("--raw_dir", default="data/hoigen_raw", help="export.py output (for --frames ('' to skip), --opening)")
    p.add_argument("--arctic_dir", default="data/arctic_processed_data_gravity",
                   help="arctic_frame.py output (for --frames; '' to skip)")
    p.add_argument("--mixed", nargs=2, default=None, metavar=("CONTACT_CFG", "MOTION_CFG"),
                   help="the hoi_gen + ARCTIC datasets of these training configs ('' to skip one), e.g. "
                        "preprocess/hoigen/configs/train_contact_mixed.yaml preprocess/hoigen/configs/train_motion_mixed.yaml")
    args = p.parse_args()
    os.chdir(ROOT)
    if args.arctic:
        arctic(args.arctic, args.device)
    if args.base_dir:
        hoigen(os.path.abspath(args.base_dir), args.max_seqs, args.seed)
    if args.frames:
        frames(args.raw_dir, args.arctic_dir)
    if args.opening:
        opening(args.raw_dir, args.arctic_raw)
    if args.mixed:
        mixed(*args.mixed)
    print("\n%d check(s) failed" % len(FAILS) if FAILS else "\nall checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
