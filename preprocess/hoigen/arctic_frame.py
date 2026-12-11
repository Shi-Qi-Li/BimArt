'''
ARCTIC in the "gravity" template frame, so ARCTIC and the converted hoi_gen data (export.py, default rule) put
their objects in their template frames by exactly the same rule. Run in `bimart_env` from the BimArt root:

    python preprocess/hoigen/arctic_frame.py --workers 24

Reads ARCTIC's raw data (data/arctic_raw: raw_seqs + meta, as BimArt's own preprocessing) for the sequences in
data/arctic_processed_data and writes, under --out (default data/arctic_processed_data_gravity):
    <category>/<subject>/<sequence>_processed_{hand,obj}_features.npy  BimArt's layout and keys, all 301 sequences,
                                                                       so BimArt's own split picks the same 44 test
                                                                       sequences (278 test windows)
    mesh_dict_unit_sphere_085_no_recenter.npy                          assets/'s mesh dict, re-framed
    arctic_frames.json                                                 per object: the rule's inputs and result
    features_report.jsonl                                              per sequence: check results
BimArt's own data/arctic_processed_data and assets/ are not touched. data.py's install_arctic() (used by
run_bimart.py's *_arctic modes) makes BimArt's scripts read this folder's mesh dict.

The rule, per object. ARCTIC's template already turns the top part about its z axis through the origin, as
export.py's frames do, so only two things can differ from export.py's "gravity" rule:
  * z sign. Vertical hinges (world up within 45 deg of z at rest) keep z up, as all 3 of ARCTIC's (espresso
    machine, microwave, scissors) already do. Other hinges: z is signed so that a positive angle opens the part,
    read from the shape (hoigen_utils.opening_sign, as export.py does). All 8 already do, so no z flips: ARCTIC's
    angle 0 is the closed pose of every object. (Until 2026-12-11 opening was taken as away from the median starting
    angle; ketchup and phone sequences start open, so their z was flipped by mistake. Models trained on those frames
    need them for evaluation: arctic_frames_before_20261211.json.)
  * the turn about z: hoigen_utils.gravity_axes, the function export.py uses, with world up (+z) and the
    object -> person direction (+y: ARCTIC's subject faces -y; measured, object -> pelvis is +y in every object's
    sequences) at rest, i.e. at each sequence's first frame, averaged over the object's sequences.
New template coordinates v' = M v (rows of M: the new axes in ARCTIC's template coordinates); per frame the angle
becomes sigma * angle and the rotation Rg M^T; translation, MANO, template points, faces, parts and scale are
unchanged, so the object and hands in the world are exactly ARCTIC's.

Features: features.features() (BimArt's feature code; check.py --arctic shows it reproduces
data/arctic_processed_data) on the re-framed template and states. Checks per sequence, against
data/arctic_processed_data: posed object in the world (template + state), contact distances (frame-independent),
and the object-frame hand keypoints and object points (must be ARCTIC's turned by M).

Standalone, test set only (another machine, without BimArt's processed ARCTIC data): only ARCTIC's raw data
(raw_seqs/<subject>/<sequence>.{object,mano}.npy of the 44 test sequences, ~14 MB, and meta/object_vtemplates,
~3 MB), assets/ and MANO are needed. The frames come from the committed preprocess/hoigen/arctic_frames.json (the
frames this script computed from all 301 sequences), the sequences from assets/test_filenames.txt:

    python preprocess/hoigen/arctic_frame.py --ref_dir "" --frames_json preprocess/hoigen/arctic_frames.json

It writes the 44 test sequences and the mesh dict; BimArt's split then picks the same 278 test windows. Only the
world-space object check runs (the others need data/arctic_processed_data).
'''
import argparse
import glob
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.append(p)
import hoigen_utils as hu  # noqa: E402

CATEGORIES = ["box", "espressomachine", "ketchup", "laptop", "microwave", "mixer", "notebook", "phone",
              "scissors", "waffleiron", "capsulemachine"]
WORLD_UP = np.array([0.0, 0.0, 1.0])
TOWARD_PERSON = np.array([0.0, 1.0, 0.0])  # object -> person in ARCTIC's world (export.TOWARD_PERSON["arctic"])
CHECK_TOL = 1e-5    # m


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", default="data/arctic_raw")
    p.add_argument("--ref_dir", default="data/arctic_processed_data",
                   help="BimArt's ARCTIC features: the sequence list and the reference for the checks; '' = without "
                        "them: the test sequences of assets/test_filenames.txt, frames from --frames_json")
    p.add_argument("--frames_json", default=None,
                   help="take each object's frame from this arctic_frames.json (e.g. preprocess/hoigen/arctic_frames.json) "
                        "instead of computing it from all sequences")
    p.add_argument("--frames_only", default=None, metavar="JSON",
                   help="compute the object frames, write them to this file and stop (no features)")
    p.add_argument("--out", default="data/arctic_processed_data_gravity")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    p.add_argument("--device", default="cpu")
    p.add_argument("--force", action="store_true", help="recompute sequences whose features exist")
    p.add_argument("--only", nargs="*", default=None, help="only these sequences, <category>/<subject>/<sequence> "
                   "(the object frames still come from all of them)")
    return p.parse_args()


def test_sequences():
    '''(category, subject, sequence) of ARCTIC's test sequences, from BimArt's assets/test_filenames.txt (window
    names <sequence>_<subject>_<start>), in BimArt's order.'''
    out = []
    for line in open(os.path.join(ROOT, "assets/test_filenames.txt")):
        if line.strip():
            seq, subject, _ = line.strip().rsplit("_", 2)
            if (seq.split("_")[0], subject, seq) not in out:
                out.append((seq.split("_")[0], subject, seq))
    return out


def sequences(ref_dir):
    '''(category, subject, sequence) of every sequence in BimArt's processed ARCTIC data.'''
    out = []
    for c in CATEGORIES:
        for f in sorted(glob.glob(os.path.join(ref_dir, c, "*", "*_processed_hand_features.npy"))):
            out.append((c, f.split("/")[-2], os.path.basename(f)[:-len("_processed_hand_features.npy")]))
    return out


def unit_mean(vs):
    m = np.mean(vs, 0)
    return m / np.linalg.norm(m)


def object_frame(cat, states, verts, parts):
    '''The rule for one object from its template (as stored) and its sequences' states -> (M, sigma, info).'''
    rest = [R.from_rotvec(st[0, 1:4]).as_matrix() for st in states]
    ups = np.array([Rg.T @ WORLD_UP for Rg in rest])        # world up at rest, ARCTIC template coordinates
    tows = np.array([Rg.T @ TOWARD_PERSON for Rg in rest])  # object -> person at rest
    up, tow = unit_mean(ups), unit_mean(tows)
    cos_up = float(up[2])
    start = float(np.median([st[0, 0] for st in states]))
    # ARCTIC turns the top part (0) about -z by its angle; compare the closest and widest angles in use
    lo, hi = np.percentile(np.concatenate([st[:, 0] for st in states]), [1, 99])
    opens, margin = hu.opening_sign(verts[parts == 0].astype(np.float64), verts[parts == 1].astype(np.float64),
                                    np.array([0.0, 0.0, -1.0]), float(lo), float(hi))
    if abs(cos_up) >= hu.VERTICAL_COS:
        sigma, z_rule = (1.0 if cos_up > 0 else -1.0), "vertical hinge: z up"
    else:
        assert opens, "%s: no closed side" % cat
        sigma, z_rule = opens, "positive angle opens (from the shape)"
    x, y, z, hinge = hu.gravity_axes(sigma * np.array([0.0, 0.0, 1.0]), up, tow)
    M = np.stack([x, y, z])
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-9) and np.linalg.det(M) > 0
    spread = lambda vs, m: float(np.degrees(np.arccos(np.clip(vs @ m, -1, 1))).max())
    info = {"category": cat, "sequences": len(states), "hinge": hinge, "hinge_up_cos": round(cos_up, 4),
            "z_rule": z_rule, "sigma": sigma, "flipped_z": sigma < 0,
            "turn_rule": "x = toward the person at rest" if hinge == "vertical" else "y = world up at rest",
            "start_angle_median": round(start, 4), "opens": opens, "open_margin": round(margin, 4),
            "up_rest_arctic": np.round(up, 4).tolist(), "up_rest_spread_deg": round(spread(ups, up), 2),
            "toward_rest_arctic": np.round(tow, 4).tolist(), "toward_rest_spread_deg": round(spread(tows, tow), 2),
            "M": M.tolist(), "up_template": np.round(M @ up, 4).tolist(), "toward_template": np.round(M @ tow, 4).tolist(),
            "turn_about_z_deg": round(float(np.degrees(np.arctan2(M[0, 1], M[0, 0]))), 2)}
    return M, sigma, info


def reframe_state(state, M, sigma):
    '''ARCTIC's [T, 7] state (angle, rotvec, translation in mm) for the template turned by M.'''
    out = state.astype(np.float64).copy()
    out[:, 0] = sigma * out[:, 0]
    out[:, 1:4] = (R.from_rotvec(out[:, 1:4]) * R.from_matrix(M.T)).as_rotvec()   # Rg' = Rg M^T
    return out.astype(state.dtype)


# ------------------------------------------------------------------ workers
_W = {}


def init_worker(device, threads, raw_dir, frames):
    from preprocess.hoigen import features as F
    from utils import data_util
    F.init_worker(device, threads)
    _W.update(F._W)
    raw = data_util.load_mesh_dict(raw_dir + "/", CATEGORIES)
    unit = data_util.load_unit_mesh_dict()
    _W["obj"] = {}
    for c in CATEGORIES:
        M, sigma = np.array(frames[c]["M"]), frames[c]["sigma"]
        _W["obj"][c] = {"verts": raw[c]["verts"] @ M.T, "parts": raw[c]["parts"], "unit": unit[c]["verts"] @ M.T,
                        "M": M, "sigma": sigma, "verts_old": raw[c]["verts"]}


def process(job):
    (cat, subject, seq), raw_dir, ref_dir, out, force = job
    from preprocess.hoigen import features as F
    from utils import data_util
    t0 = time.time()
    rel = "%s/%s/%s" % (cat, subject, seq)
    res = {"rel": rel}
    hand_path = os.path.join(out, cat, subject, seq + "_processed_hand_features.npy")
    obj_path = os.path.join(out, cat, subject, seq + "_processed_obj_features.npy")
    try:
        if os.path.exists(hand_path) and os.path.exists(obj_path) and not force:
            res["skipped"] = "exists"
            return res
        o = _W["obj"][cat]
        M, sigma = o["M"], o["sigma"]
        state_old = np.load(os.path.join(raw_dir, "raw_seqs", subject, seq + ".object.npy"), allow_pickle=True)
        mano = np.load(os.path.join(raw_dir, "raw_seqs", subject, seq + ".mano.npy"), allow_pickle=True).item()
        state = reframe_state(state_old, M, sigma)
        hand, obj, _, _ = F.features(mano, state, o["verts"], o["parts"], o["unit"], len(o["verts"]),
                                     _W["layer"], _W["hand_index"], _W["bps"], _W["device"], cat)
        T = len(state)
        f = np.unique(np.linspace(0, T - 1, 9).astype(int))
        sd, so = state[f].astype(np.float64), state_old[f].astype(np.float64)
        sd[:, 4:] /= 1000
        so[:, 4:] /= 1000
        world_new = data_util.object_verts_to_world_batch(o["verts"], o["parts"], sd)
        world_old = data_util.object_verts_to_world_batch(o["verts_old"], o["parts"], so)
        res["world_object_err_m"] = float(np.abs(world_new - world_old).max())
        if not ref_dir:   # standalone: no BimArt features to compare with
            if res["world_object_err_m"] > CHECK_TOL:
                raise ValueError("check failed: world object %.2e m" % res["world_object_err_m"])
            os.makedirs(os.path.dirname(hand_path), exist_ok=True)
            np.save(hand_path, hand)
            np.save(obj_path, obj)
            res.update(frames=T, seconds=round(time.time() - t0, 1))
            return res
        # checks against ARCTIC's own data
        ref_h = np.load(os.path.join(ref_dir, cat, subject, seq + "_processed_hand_features.npy"), allow_pickle=True).item()
        ref_o = np.load(os.path.join(ref_dir, cat, subject, seq + "_processed_obj_features.npy"), allow_pickle=True).item()
        res["contact_dist_err_m"] = float(max(np.abs(obj["contact_dict"][s]["dist"] - ref_o["contact_dict"][s]["dist"]).max()
                                              for s in ("left", "right")))
        kp = hand["kp"].reshape(T, -1, 3)
        kp_ref = ref_h["kp"].reshape(T, -1, 3) @ M.T
        res["object_frame_hands_err_m"] = float(np.abs(kp - kp_ref).max())
        res["object_frame_points_err"] = float(np.abs(obj["obj_cano_verts_dense"] - ref_o["obj_cano_verts_dense"] @ M.T).max())
        res["world_hands_err_m"] = float(max(np.abs(hand[k] - ref_h[k]).max() for k in ("left_hand_verts", "right_hand_verts")))
        res["same_keys"] = sorted(hand) == sorted(ref_h) and sorted(obj) == sorted(ref_o)
        bad = [k for k in ("world_object_err_m", "contact_dist_err_m", "object_frame_hands_err_m",
                           "object_frame_points_err", "world_hands_err_m") if res[k] > CHECK_TOL]
        if bad or not res["same_keys"]:
            raise ValueError("check failed: %s" % ({k: res[k] for k in bad} if bad else "keys differ"))
        os.makedirs(os.path.dirname(hand_path), exist_ok=True)
        np.save(hand_path, hand)
        np.save(obj_path, obj)
        res.update(frames=T, seconds=round(time.time() - t0, 1))
    except Exception as e:
        res.update(error=repr(e), traceback=traceback.format_exc())
    return res


def main():
    args = parse_args()
    from utils import data_util
    if args.ref_dir:
        seqs = sequences(args.ref_dir)
        print("%d ARCTIC sequences in %s" % (len(seqs), args.ref_dir), flush=True)
    else:
        if not args.frames_json:
            sys.exit("without --ref_dir the object frames must come from --frames_json (they are computed from all "
                     "301 sequences, which need BimArt's processed list)")
        seqs = test_sequences()
        print("%d ARCTIC test sequences (assets/test_filenames.txt), standalone" % len(seqs), flush=True)
    frames = {}
    if args.frames_json:
        with open(args.frames_json) as f:
            frames = json.load(f)["objects"]
        print("object frames from %s" % args.frames_json, flush=True)
    raw = {} if args.frames_json else data_util.load_mesh_dict(args.raw_dir + "/", CATEGORIES)
    for c in ([] if args.frames_json else CATEGORIES):
        states = [np.load(os.path.join(args.raw_dir, "raw_seqs", s, q + ".object.npy"), allow_pickle=True)
                  for cc, s, q in seqs if cc == c]
        M, sigma, info = object_frame(c, states, np.asarray(raw[c]["verts"]), np.asarray(raw[c]["parts"]))
        frames[c] = info
        print("%-16s %-10s z %s, %s; turn about z %+7.1f deg; rest up spread %.1f deg, toward spread %.1f deg"
              % (c, info["hinge"], "flipped" if info["flipped_z"] else "kept", info["turn_rule"],
                 info["turn_about_z_deg"], info["up_rest_spread_deg"], info["toward_rest_spread_deg"]), flush=True)
    os.makedirs(args.out if not args.frames_only else os.path.dirname(os.path.abspath(args.frames_only)), exist_ok=True)
    with open(args.frames_only or os.path.join(args.out, "arctic_frames.json"), "w") as f:
        json.dump({"rule": "gravity (hoigen_utils.gravity_axes), see arctic_frame.py", "objects": frames}, f, indent=1)
    if args.frames_only:
        print("object frames written to %s" % args.frames_only)
        return
    unit = data_util.load_unit_mesh_dict()
    mesh_dict = {}
    for c, e in unit.items():
        e = dict(e)
        if c in frames:
            e["verts"] = np.asarray(e["verts"]) @ np.array(frames[c]["M"]).T
        mesh_dict[c] = e
    np.save(os.path.join(args.out, hu.MESH_DICT_NAME), mesh_dict)

    todo = [s for s in seqs if args.only is None or "/".join(s) in set(args.only)]
    jobs = [(s, os.path.abspath(args.raw_dir), os.path.abspath(args.ref_dir) if args.ref_dir else "", os.path.abspath(args.out),
             args.force) for s in todo]
    results = []
    with Pool(args.workers, initializer=init_worker,
              initargs=(args.device, args.threads, os.path.abspath(args.raw_dir), frames)) as pool:
        for i, res in enumerate(pool.imap_unordered(process, jobs)):
            results.append(res)
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                print("%d / %d (%d failed)" % (i + 1, len(jobs), sum("error" in r for r in results)), flush=True)
    results.sort(key=lambda r: r["rel"])
    with open(os.path.join(args.out, "features_report.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    bad = [r for r in results if "error" in r]
    done = [r for r in results if "frames" in r]
    print("%d sequences written, %d skipped (exist), %d failed" % (len(done), len(results) - len(done) - len(bad), len(bad)))
    for r in bad[:10]:
        print("FAILED", r["rel"], r["error"])
    for k in ("world_object_err_m", "contact_dist_err_m", "object_frame_hands_err_m", "object_frame_points_err",
              "world_hands_err_m"):
        if done and all(k in r for r in done):
            print("  max %-26s %.2e" % (k, max(r[k] for r in done)))


if __name__ == "__main__":
    main()
