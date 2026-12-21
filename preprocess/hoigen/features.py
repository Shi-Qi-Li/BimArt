'''
Step 2 of 2: BimArt features for the clips export.py wrote. Run in the conda env `bimart_env`, from the BimArt root:

    python preprocess/hoigen/features.py --workers 24

Writes, under --out (default data/hoigen_processed_data), the layout BimArt's loaders read:
    <object key>/<source>/<sequence>_processed_hand_features.npy   same keys as preprocess/hand_feature_preprocess.py
    <object key>/<source>/<sequence>_processed_obj_features.npy    same keys as preprocess/obj_feature_preprocess.py
    mesh_dict_unit_sphere_085_no_recenter.npy                      like assets/, one entry per object key
    split.json                                                     the sequences the loaders read: all under "train"
                                                                   (--test_frac > 0 holds out objects per source)
    features_report.jsonl                                          per clip: frames, windows, check errors
Both feature files also hold "hand_state" ([T, 2], hoi_gen codes) and "frame_offset" (hoi_gen frame of saved
frame 0); preprocess/hoigen/data.py builds the windows from hand_state.

The feature code below is BimArt's (HandFeaturePreprocess.process_hand, ObjFeaturePreprocess.compute_obj_features
and compute_contact_dist), with two differences: it runs on --device (BimArt's helpers hard-code .cuda()), and the
object template comes from the exported template.npz (its vertices are the surface samples; num_feature_verts lets
the features use a leading subset, all of them by default). On ARCTIC raw data it reproduces
data/arctic_processed_data (check.py --arctic).

Slider clips (export.py --joint_type prismatic; template.npz joint_type "prismatic"):

    python preprocess/hoigen/features.py --raw_dir data/hoigen_raw_prismatic    # -> data/hoigen_processed_prismatic

The same features, with BimArt's object posing replaced by hoigen_utils.slide_verts_to_world_batch: the top part
moves by state[0] (metres) along the template's z axis instead of turning by it. The unit-sphere copy of the
template (the mesh dict entry, from which the BPS features come) is scaled so that the farthest vertex is at 0.85
over the clip's whole travel, not only at rest (a slide, unlike a turn about the origin, changes distances from
it): unit_entry; the slide is then scaled with it, state[0] * scale. The entry carries joint_type "prismatic" and
slide_range (metres). Hinge clips are computed exactly as before.
'''
import argparse
import copy
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.append(p)
import hoigen_utils as hu  # noqa: E402

CHECK_TOL = 1e-4  # m: BimArt's posing and MANO layer vs the exporter's independent reconstruction


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", default="data/hoigen_raw", help="export.py output")
    p.add_argument("--out", default=None, help="default data/hoigen_processed_data, or data/hoigen_processed_prismatic "
                                               "for --raw_dir data/hoigen_raw_prismatic")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    p.add_argument("--device", default="cpu")
    p.add_argument("--test_frac", type=float, default=0.0,
                   help="objects held out for test, per source (default 0: every sequence is training data)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="recompute clips whose features exist (those older than their export always are)")
    args = p.parse_args()
    if args.out is None:
        args.out = ("data/hoigen_processed_prismatic" if os.path.normpath(args.raw_dir).endswith("_prismatic")
                    else "data/hoigen_processed_data")
    return args


# ------------------------------------------------------------- BimArt pieces
def create_mano_layer(device):
    '''utils/mano_utils.create_mano_layer on any device (same smplx.create arguments).'''
    import smplx
    model_path = os.path.join(ROOT, "assets/mano_v1_2/")
    return {s: smplx.create(model_path, "mano", use_pca=False, is_rhand=(s == "right"), num_pca_comps=45,
                            is_Euler=False, flat_hand_mean=False, scale=1.0).to(device) for s in ("right", "left")}


def mano_to_tensor(mano_dict, device):
    '''utils/data_util.NpDictToTensor on any device.'''
    import torch
    out = {}
    for side, d in mano_dict.items():
        out[side] = {k: torch.from_numpy(np.array(v)).to(device).float() for k, v in d.items()}
    return out


def features(mano_dict, state_raw, verts_m, parts, unit_verts, n_feat, layer, hand_index, bps_points, device,
             category, slider_scale=None):
    '''BimArt's hand and object features for one sequence.

    mano_dict: ARCTIC raw mano dict; state_raw: [T, 7] float32 with translation in mm; verts_m / unit_verts:
    template vertices in metres / in the unit sphere; parts: per vertex, 0 top, 1 bottom. Only the first n_feat
    vertices are used. slider_scale: for a slider template, its unit-sphere scale (unit_verts = verts_m * scale): the
    top part slides by state[0] metres, by state[0] * scale in the unit sphere; None: BimArt's hinge.
    Returns (hand features dict, object features dict, MANO vertices left, right).
    '''
    from utils import data_util, mano_utils
    pose = data_util.object_verts_to_world_batch if slider_scale is None else hu.slide_verts_to_world_batch
    obj_t = 4
    obj_state_div = state_raw.copy()
    obj_state_div[:, obj_t:] /= 1000  # divide translation, so that it is consistent with hand unit
    seq_len = obj_state_div.shape[0]
    obj_state_artionly = obj_state_div.copy()
    obj_state_artionly[:, 1:] = np.zeros_like(obj_state_div[:, 1:])
    fv, fp, fu = verts_m[:n_feat], parts[:n_feat], unit_verts[:n_feat]

    # ---------------- HandFeaturePreprocess.process_hand
    mano_dict = copy.deepcopy(mano_dict)
    obj_cano_verts_dense = pose(fv, fp, obj_state_artionly)
    mano_tensor_dict = mano_to_tensor(mano_dict, device)
    hand_verts_l_all, keypoints_l_all = mano_utils.get_hand_verts_joints(layer, "left", mano_tensor_dict)
    hand_verts_r_all, keypoints_r_all = mano_utils.get_hand_verts_joints(layer, "right", mano_tensor_dict)
    left_root = mano_utils.get_mano_offset(layer, mano_tensor_dict, "left").detach().cpu().numpy()
    right_root = mano_utils.get_mano_offset(layer, mano_tensor_dict, "right").detach().cpu().numpy()
    mano_dict["left"]["root"] = left_root
    mano_dict["right"]["root"] = right_root
    # (process_hand also builds MANO parameters in the object frame, mano_dict_cano, but never saves them)
    hand_sampled_l = hand_verts_l_all[:, hand_index]
    hand_sampled_r = hand_verts_r_all[:, hand_index]
    hand_sampled_l_cano = data_util.canonicalize_pointcloud(
        hand_sampled_l, obj_state_div[:, obj_t:], obj_state_div[:, 1:obj_t])
    hand_sampled_r_cano = data_util.canonicalize_pointcloud(
        hand_sampled_r, obj_state_div[:, obj_t:], obj_state_div[:, 1:obj_t])
    hand = {}
    hand["category"] = category
    hand["mano_dict"] = mano_dict
    hand["left_hand_verts"] = hand_verts_l_all
    hand["right_hand_verts"] = hand_verts_r_all
    hand["left_hand_sampled_verts"] = hand_sampled_l
    hand["right_hand_sampled_verts"] = hand_sampled_r
    hand["right_hand_sampled_verts_cano"] = hand_sampled_r_cano
    hand["left_hand_sampled_verts_cano"] = hand_sampled_l_cano
    hand["left_hand_keypoints"] = keypoints_l_all
    hand["right_hand_keypoints"] = keypoints_r_all
    # get_action_kp_feature
    keypoints_concat = np.concatenate((hand_sampled_l_cano[0:seq_len], hand_sampled_r_cano[0:seq_len]), axis=1)
    hand["kp"] = keypoints_concat.reshape(keypoints_concat.shape[0], -1)
    # get_dirvec_feature
    trees = [cKDTree(b) for b in obj_cano_verts_dense]
    dirvec_concat = []
    for t in range(seq_len):
        _, point_idx_l = trees[t].query(hand_sampled_l_cano[t], 1)
        _, point_idx_r = trees[t].query(hand_sampled_r_cano[t], 1)
        left_distvec = obj_cano_verts_dense[t][point_idx_l] - hand_sampled_l_cano[t]
        right_distvec = obj_cano_verts_dense[t][point_idx_r] - hand_sampled_r_cano[t]
        dirvec_concat.append(np.concatenate((left_distvec, right_distvec), axis=0))
    hand["dirvec"] = np.array(dirvec_concat).reshape(len(dirvec_concat), -1)

    # ---------------- ObjFeaturePreprocess.compute_obj_features
    state_unit = obj_state_artionly
    if slider_scale is not None:  # a turn is the same in the unit sphere, a slide shrinks with the template
        state_unit = obj_state_artionly.copy()
        state_unit[:, 0] *= slider_scale
    obj_cano_verts_unit = pose(fu, fp, state_unit)
    top_inds = np.where(fp == 0)[0]
    bottom_inds = np.where(fp == 1)[0]
    trees = [cKDTree(b) for b in obj_cano_verts_unit[:, fp == 0]]
    bottom_tree = cKDTree(obj_cano_verts_unit[0, fp == 1])
    bps_feature, bps_inds = data_util.get_bps_feature_batch(trees, bps_points)
    bottom_bps_feature, bottom_bps_inds = data_util.get_bps_feature_from_tree(bottom_tree, bps_points)
    bottom_bps_feature = np.repeat(bottom_bps_feature[None, :], len(bps_feature), axis=0)
    bottom_bps_inds = np.repeat(bottom_bps_inds[None, :], len(bps_inds), axis=0)
    bps_feature = np.concatenate((bps_feature, bottom_bps_feature), axis=1)
    bps_inds = np.concatenate((top_inds[bps_inds], bottom_inds[bottom_bps_inds]), axis=1)
    obj = {}
    obj["category"] = category
    obj["obj_cano_verts_dense"] = obj_cano_verts_unit
    obj["obj_cano_bps"] = bps_feature
    obj["obj_cano_bps_inds"] = bps_inds
    obj["obj_world_state"] = obj_state_div
    obj["obj_cano_arti_state"] = obj_state_artionly
    # compute_contact_dist: per object vertex, distance to the nearest hand vertex, in the object frame
    rot, trans = obj_state_div[:, 1:obj_t], obj_state_div[:, obj_t:7]
    verts_left = data_util.canonicalize_pointcloud(hand_verts_l_all, trans, rot)
    verts_right = data_util.canonicalize_pointcloud(hand_verts_r_all, trans, rot)
    dl, il, dr, ir = [], [], [], []
    for t in range(seq_len):
        d, i = cKDTree(verts_left[t]).query(obj_cano_verts_dense[t], 1)
        dl.append(d)
        il.append(i)
        d, i = cKDTree(verts_right[t]).query(obj_cano_verts_dense[t], 1)
        dr.append(d)
        ir.append(i)
    obj["contact_dict"] = {"left": {"dist": np.array(dl), "index": np.array(il)},
                           "right": {"dist": np.array(dr), "index": np.array(ir)}}
    return hand, obj, hand_verts_l_all, hand_verts_r_all


# ------------------------------------------------------------------ hoi_gen
_W = {}


def init_worker(device, threads):
    import torch
    torch.set_num_threads(threads)
    os.chdir(ROOT)
    _W["device"] = device
    _W["layer"] = create_mano_layer(device)
    _W["hand_index"] = np.load(os.path.join(ROOT, "assets/part_fps_hand_index_100.npy")).astype(np.int32)
    _W["bps"] = np.load(os.path.join(ROOT, "assets/bps_normalized_part_based.npy"))


def unit_entry(template, slide=None):
    '''One mesh-dict entry like assets/mesh_dict_unit_sphere_085_no_recenter.npy (scaled so the farthest vertex
    from the template origin is at 0.85, not re-centred), plus num_feature_verts. slide: a slider clip's state[0]
    (metres): the farthest vertex over the whole travel, the rest pose (0) included, is at 0.85; the entry also
    gets joint_type "prismatic" and slide_range [lo, hi] (metres).'''
    verts = template["verts"]
    extra = {}
    if slide is None:
        scale = 0.85 / np.linalg.norm(verts, axis=1).max()
    else:
        lo, hi = min(0.0, float(np.min(slide))), max(0.0, float(np.max(slide)))
        scale = 0.85 / hu.slide_radius(verts, template["parts"], lo, hi)
        extra = {"joint_type": "prismatic", "slide_range": [lo, hi]}
    return {"verts": verts * scale, "faces": template["faces"], "parts": template["parts"], "scale": float(scale),
            "centroid": np.zeros(3), "num_feature_verts": int(template["num_feature_verts"]), **extra}


def process(job):
    row, raw_dir, out, force = job
    from utils import data_util
    t0 = time.time()
    key, seq, subject = row["key"], row["seq"], row["subject"]
    rel = "%s/%s/%s" % (key, subject, seq)
    hand_path, obj_path = hu.processed_paths(out, rel)
    template = dict(np.load(os.path.join(raw_dir, "meta/object_vtemplates", key, "template.npz")))
    stem = os.path.join(raw_dir, "raw_seqs", subject, seq)
    slider = str(template.get("joint_type", "")) == "prismatic"
    entry = unit_entry(template, np.load(stem + ".object.npy")[:, 0] if slider else None)
    pose = hu.slide_verts_to_world_batch if slider else data_util.object_verts_to_world_batch
    res = {"rel": rel, "key": key, "subject": subject}
    try:
        state = np.load(stem + ".object.npy")
        hs = np.load(stem + ".hand_state.npy")
        raw_time = max(os.path.getmtime(f) for f in (os.path.join(raw_dir, "meta/object_vtemplates", key, "template.npz"),
                                                     stem + ".object.npy", stem + ".mano.npy"))
        done = all(os.path.exists(f) and os.path.getmtime(f) >= raw_time for f in (hand_path, obj_path))
        if not done or force:  # missing, or older than the export they come from (the mesh dict is always the new one)
            mano = np.load(stem + ".mano.npy", allow_pickle=True).item()
            n = entry["num_feature_verts"]
            hand, obj, vl, vr = features(mano, state, template["verts"], template["parts"], entry["verts"], n,
                                         _W["layer"], _W["hand_index"], _W["bps"], _W["device"], key,
                                         entry["scale"] if slider else None)
            # checks against the exporter's independent reconstruction (hoi_gen link poses and MANO layer)
            chk = np.load(stem + ".check.npz")
            f = chk["frames"]
            st = state[f].copy()
            st[:, 4:] /= 1000
            posed = pose(template["verts"][:n], template["parts"][:n], st)
            res["pose_err_m"] = float(np.abs(posed - chk["obj_points_world"]).max())
            if slider:  # the unit-sphere copy (BPS features) = the metre template scaled, and inside radius 0.85
                unit = obj["obj_cano_verts_dense"]
                art = np.zeros((len(state), 7))
                art[:, 0] = state[:, 0]
                metres = pose(template["verts"][:n], template["parts"][:n], art)
                res["unit_err_m"] = float(np.abs(unit / entry["scale"] - metres).max())
                res["unit_radius_max"] = float(np.linalg.norm(unit, axis=2).max())
                if res["unit_err_m"] > 1e-6 or res["unit_radius_max"] > 0.85 + 1e-6:
                    raise ValueError("slider unit sphere: %.2e m off the metre template, radius %.4f"
                                     % (res["unit_err_m"], res["unit_radius_max"]))
            res["hand_err_m"] = float(max(np.abs(vl[f] - chk["left_verts"]).max(),
                                          np.abs(vr[f] - chk["right_verts"]).max()))
            if res["pose_err_m"] > CHECK_TOL or res["hand_err_m"] > CHECK_TOL:
                raise ValueError("check failed: pose %.2e m, hands %.2e m" % (res["pose_err_m"], res["hand_err_m"]))
            # BimArt's inference spreads the predicted contact over the posed template with potpourri3d's
            # point-cloud heat solver (data_util.densify_contact), which rejects degenerate point clouds
            import potpourri3d as pp3d
            st = state[hu.split_windows(hs, "test")].copy()
            st[:, 4:] /= 1000
            for posed in pose(entry["verts"] / entry["scale"], template["parts"], st):
                pp3d.PointCloudHeatSolver(posed)
            for d in (hand, obj):
                d["hand_state"] = hs
                d["frame_offset"] = int(row["frame_lo"])
            os.makedirs(os.path.dirname(hand_path), exist_ok=True)
            np.save(hand_path, hand)
            np.save(obj_path, obj)
        res.update(frames=int(len(state)), train_windows=len(hu.split_windows(hs, "train")),
                   test_windows=len(hu.split_windows(hs, "test")), seconds=round(time.time() - t0, 1))
    except Exception as e:
        res.update(error=repr(e), traceback=traceback.format_exc())
    return res, entry


def make_split(rels, test_frac, seed):
    '''Every sequence under "train"; with test_frac > 0, that share of the objects of each source goes to "test"
    instead (each hoi_gen object has one motion).'''
    rng = np.random.default_rng(seed)
    by_source = {}
    for r in sorted(rels):
        by_source.setdefault(r.split("/")[1], []).append(r)
    train, test = [], []
    for src in sorted(by_source):
        items = by_source[src]
        perm = rng.permutation(len(items))
        n_test = int(round(test_frac * len(items)))
        test += [items[i] for i in perm[:n_test]]
        train += [items[i] for i in perm[n_test:]]
    rule = ("no split: every sequence is training data" if not test else
            "per source, a random test_frac of the objects (one motion each) is held out")
    return {"train": sorted(train), "test": sorted(test), "test_frac": test_frac, "seed": seed, "rule": rule}


def main():
    args = parse_args()
    with open(os.path.join(args.raw_dir, "clips.jsonl")) as f:
        rows = [json.loads(l) for l in f]
    os.makedirs(args.out, exist_ok=True)
    jobs = [(r, os.path.abspath(args.raw_dir), os.path.abspath(args.out), args.force) for r in rows]
    results, mesh_dict = [], {}
    with Pool(args.workers, initializer=init_worker, initargs=(args.device, args.threads)) as pool:
        for i, (res, entry) in enumerate(pool.imap_unordered(process, jobs)):
            results.append(res)
            if "error" not in res:
                mesh_dict[res["key"]] = entry
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print("%d / %d (%d failed)" % (i + 1, len(jobs), sum("error" in r for r in results)), flush=True)
    results.sort(key=lambda r: r["rel"])
    report = os.path.join(args.out, "features_report.jsonl")
    if os.path.exists(report):  # clips whose features already existed keep the check results of the run that made them
        with open(report) as f:
            prev = {r["rel"]: r for r in map(json.loads, f)}
        for r in results:
            if "error" not in r and "pose_err_m" not in r and r["rel"] in prev:
                for k in ("pose_err_m", "hand_err_m"):
                    if k in prev[r["rel"]]:
                        r[k] = prev[r["rel"]][k]
    with open(report, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    np.save(os.path.join(args.out, hu.MESH_DICT_NAME), mesh_dict)
    good = [r["rel"] for r in results if "error" not in r]
    split = make_split(good, args.test_frac, args.seed)
    with open(os.path.join(args.out, hu.SPLIT_NAME), "w") as f:
        json.dump(split, f, indent=1)
    bad = [r for r in results if "error" in r]
    print("features for %d clips (%d failed); %d train / %d test sequences"
          % (len(good), len(bad), len(split["train"]), len(split["test"])))
    for r in bad[:10]:
        print("FAILED", r["rel"], r["error"])
    errs = [r for r in results if "pose_err_m" in r]
    if errs:
        print("check errors max: object pose %.2e m, MANO vertices %.2e m"
              % (max(r["pose_err_m"] for r in errs), max(r["hand_err_m"] for r in errs)))


if __name__ == "__main__":
    main()
