'''
Checks for the hoi_gen -> BimArt conversion. Run in `bimart_env` from the BimArt root.

    python preprocess/hoigen/check.py --arctic box/s01/box_grab_01 laptop/s10/laptop_use_01
        features.py's feature code on ARCTIC raw data vs BimArt's own output in data/arctic_processed_data
    python preprocess/hoigen/check.py --base_dir data/hoigen_processed_data [--max_seqs 200]
        the converted data: windows obey the crop and the no-hand rule, samples have the keys, shapes and dtypes
        of BimArt's ARCTIC samples, the mesh dict is consistent, and attached hands touch the object in the features
        (without a test split, the test-mode checks use train sequences)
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
        ok = (len(e["parts"]) == len(e["verts"]) == n and e["faces"].min() >= 0 and e["faces"].max() < n
              and abs(np.linalg.norm(e["verts"], axis=1).max() - 0.85) < 1e-9 and set(np.unique(e["parts"])) == {0, 1}
              and (e["parts"][e["faces"]] == e["parts"][e["faces"][:, :1]]).all())
        bad += [key] if not ok else []
    check(not bad, "mesh dict: one part per vertex, faces on the samples and within one part, max radius 0.85")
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arctic", nargs="*", default=None, help="ARCTIC sequences <category>/<subject>/<sequence>")
    p.add_argument("--base_dir", default=None, help="converted hoi_gen data")
    p.add_argument("--max_seqs", type=int, default=200, help="sequences per split to load (0 = all)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.chdir(ROOT)
    if args.arctic:
        arctic(args.arctic, args.device)
    if args.base_dir:
        hoigen(os.path.abspath(args.base_dir), args.max_seqs, args.seed)
    print("\n%d check(s) failed" % len(FAILS) if FAILS else "\nall checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
