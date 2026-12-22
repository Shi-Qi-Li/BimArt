'''
BimArt's metrics per window, on inference outputs (<npy_dir>/<seq>_<subject>_<start>_batch<b>_run<i>_kp.npy), so a
report can break them down by object and compare runs window by window. ARCTIC uses the legacy metrics:

  * pen      frames where some hand vertex is more than 1 cm inside the object (pysdf), of all frames;
  * contact  frames where the object moves (some vertex > 1e-5 m to the next frame) and some hand vertex is within
             5 mm of it or inside, of those moving frames (the last frame never counts);
  * art      frames where the articulation angle changes by more than 0.001 rad and some hand vertex is within 5 mm
             of the moving part (rebuilt by ArtiContactPercentageMetric.filter_and_reconstruct_mesh), of those frames;
  * accel    mean norm of the hands' vertex accelerations (JitterMetric);
  * apd      mean pairwise distance between the window's samples (APDMetric), with two or more runs.

For HOI-Gen, pass --hoigen_raw_dir for the export that matches the predictions. Contact and articulation use
unsigned 5 mm distances to the original object triangles. Penetration tests all objects for 1 cm depth and
estimates interiors for open components using fixed ray pairs. A slider is articulating when its displacement
changes by more than 0.1 mm between adjacent frames. --object_split adds holdout summaries.

Pen, contact, art and accel use the lowest run number. BimArt's legacy script uses the first directory entry:
the same on a 1-sample folder, any of the runs on a 10-sample one. Summaries scale accel and apd by 100 as BimArt.
pysdf's inside/outside test is not deterministic near the surface: BimArt's own metric classes run twice on the same
278 windows (experiments/motion_model_mixed, 2026-12-11) gave 279 vs 280 penetrating frames and 10,129 vs 10,133
articulation-contact frames. This script lands within that noise of the official evaluation.json (Contact 99.058 and
Accel 0.1592 equal; Pen 1.5737 vs 1.5681, one frame; Art 83.584 vs 83.559, three frames).
Each row also has, per hand, contact with the moving part on articulating frames, and the distance between the
predicted and the real hands (cm, mean over vertices and frames; run 0 and the best run).

Run in bimart_env from the BimArt root:

    python preprocess/hoigen/eval_windows.py experiments/motion_model_foldC_mixed/eval_output/test_inference \
           --out experiments/motion_model_foldC_mixed/metrics/windows_test_inference.json --workers 32
'''
import argparse
import collections
import json
import os
from pathlib import Path
import re
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# subject: ARCTIC's s01..s10, or a hoi_gen source (aoc, articraft, artiverse, physag3d; object_split.py test outputs)
NAME = re.compile(r"^(?P<seq>.+)_(?P<subject>s\d+|[a-z0-9]+)_(?P<start>\d+)_batch(?P<batch>\d+)_run(?P<run>\d+)_kp\.npy$")
ARCTIC_KINDS = ("grab", "use")
PEN_THRES = 0.01        # bimart_metrics.py: PenetrationDepthMetric(thres=0.01)
CONTACT_THRES = -0.005  # metric_util: "negative means away from the surface"
MOVE_TOL = 1e-5         # metric_util: object moving between frames
ART_TOL = 0.001         # metric_util: articulation angle changing between frames
SLIDE_ART_TOL_M = 0.0001


def window_key(seq, subject, start):
    '''The window's name without the batch and run numbers: the same window in every run of every model.'''
    return "%s_%s_%s" % (seq, subject, start)


def parse(name):
    m = NAME.match(name)
    if not m:
        return None
    seq = m["seq"]
    kind = seq.split("_")[1]
    return {"key": window_key(seq, m["subject"], m["start"]), "seq": seq, "category": seq.split("_")[0],
            "kind": kind if kind in ARCTIC_KINDS else None, "subject": m["subject"], "start": int(m["start"]),
            "batch": int(m["batch"]), "run": int(m["run"])}


def hands(d, key):
    return d[key]["left"]["verts"].squeeze(), d[key]["right"]["verts"].squeeze()


def is_hoigen(info):
    return not re.fullmatch(r"s\d+", info["subject"])


def window(job, hoigen_raw_dir=None, key="pred"):
    '''One window: its run files (sorted by run) -> row.'''
    import trimesh
    from pysdf import SDF
    from utils import metric_util
    npy_dir, files = job
    info = parse(files[0])
    if is_hoigen(info) and hoigen_raw_dir is None:
        raise ValueError("HOI-Gen evaluation requires the matching raw export")
    runs = [np.load(os.path.join(npy_dir, f), allow_pickle=True).item() for f in files]
    d = runs[0]
    ov, faces = d["obj_verts"].squeeze(), d["obj_faces"]
    parts, states = d["obj_parts"].squeeze(), np.asarray(d["obj_gt_states"]).squeeze(0)
    L, R = hands(d, key)
    H = np.concatenate([L, R], axis=1)
    nL = L.shape[1]
    T = ov.shape[0]
    moving = np.r_[np.max(np.abs(np.diff(ov, axis=0)), axis=(1, 2)) > MOVE_TOL, False]
    slider = d.get("obj_joint_type") == "prismatic"
    articulating = np.r_[np.abs(np.diff(states[:, 0])) > (SLIDE_ART_TOL_M if slider else ART_TOL), False]
    if hoigen_raw_dir is not None:
        from preprocess.hoigen import mesh_eval

        geometry = mesh_eval.score(hoigen_raw_dir, info["category"], H, ov, states, nL, moving, articulating)
    else:
        arti = metric_util.ArtiContactPercentageMetric()
        geometry = dict(pen=0, con=0, art=0, art_left=0, art_right=0)
        for i in range(T):
            sdf = SDF(ov[i], faces)(H[i])
            geometry["pen"] += int(np.max(sdf) > PEN_THRES)
            if moving[i]:
                geometry["con"] += int(np.max(sdf) > CONTACT_THRES)
            if articulating[i]:
                mv, mf = arti.filter_and_reconstruct_mesh(ov[i], faces, parts)
                tm = trimesh.Trimesh(vertices=mv, faces=mf)
                s = SDF(tm.vertices, tm.faces)(H[i])
                geometry["art"] += int(np.max(s) > CONTACT_THRES)
                geometry["art_left"] += int(np.max(s[:nL]) > CONTACT_THRES)
                geometry["art_right"] += int(np.max(s[nL:]) > CONTACT_THRES)
    row = dict(info, run=None, batch=info["batch"], runs=len(runs), frames=T, mov=int(moving.sum()),
               n_art=int(articulating.sum()), **geometry,
               accel=float(metric_util.JitterMetric().compute_jitter(H)),
               travel_m=float(np.linalg.norm(states[:, 4:] - states[0, 4:], axis=1).max()))
    row["slide_range_m" if slider else "angle_range"] = float(np.ptp(states[:, 0]))
    if len(runs) > 1:
        P = np.stack([np.concatenate(hands(r, key), axis=1) for r in runs])
        row["apd"] = float(metric_util.APDMetric().compute_apd_large(P))
    if "gt" in d:
        G = np.concatenate(hands(d, "gt"), axis=1)
        err = [100 * float(np.linalg.norm(np.concatenate(hands(r, key), axis=1) - G, axis=-1).mean()) for r in runs]
        row["hand_err_cm"], row["hand_err_best_cm"] = err[0], min(err)
    return row


def summary(rows):
    '''Pooled as BimArt: frame counts summed over windows; accel and apd averaged over windows, x100.'''
    s = lambda k: sum(r[k] for r in rows)  # noqa: E731
    pct = lambda a, b: float("%.5g" % (100.0 * s(a) / s(b))) if s(b) else None  # noqa: E731
    apd = [r["apd"] for r in rows if "apd" in r]
    pen_denominator = "pen_frames" if "pen_frames" in rows[0] else "frames"
    out = {"windows": len(rows), "Penetration_1cm": pct("pen", pen_denominator), "Contact": pct("con", "mov"),
           "Articulation": pct("art", "n_art"), "Accel": float("%.5g" % (100 * np.mean([r["accel"] for r in rows]))),
           "APD_multi": float("%.5g" % (100 * np.mean(apd))) if apd else None}
    if pen_denominator == "pen_frames":
        out.update(
            Penetration_1cm_coverage=pct("pen_frames", "frames"),
            Penetration_1cm_confirmed_all=pct("pen_confirmed", "frames"),
            penetration_frames_scored=s("pen_frames"),
            penetration_frames_total=s("frames"),
            penetration_objects_scored=len({r["category"] for r in rows if r["pen_frames"]}),
        )
        if "pen_estimated" in rows[0]:
            out.update(
                Penetration_1cm_estimated_only=pct("pen_estimated", "frames"),
                penetration_objects_with_open_components=len({r["category"] for r in rows if r["pen_open_components"]}),
            )
    if all("hand_err_cm" in r for r in rows):
        out["hand_err_cm"] = float(np.mean([r["hand_err_cm"] for r in rows]))
        out["hand_err_best_cm"] = float(np.mean([r["hand_err_best_cm"] for r in rows]))
    return out


def use_cpu_storage():
    """Load saved CUDA tensor metadata on scoring workers with no GPU."""
    from torch.serialization import register_package

    def load_cuda_on_cpu(storage, location):
        if location.startswith("cuda"):
            return storage

    register_package(0, lambda storage: None, load_cuda_on_cpu)


def split_windows(split):
    expected = {}
    for rel in split["test"]:
        obj = split["test_objects"][rel]
        _, subject, seq = rel.split("/")
        for start in obj["windows"]:
            key = window_key(seq, subject, start)
            if key in expected:
                raise ValueError(f"Duplicate holdout window in the split: {key}")
            expected[key] = obj
    return expected


def holdout_summary(rows, expected):
    subsets = collections.defaultdict(list)
    for row in rows:
        obj = expected[row["key"]]
        row.update({field: obj[field] for field in ("set", "type", "family")})
        if "held_out_by" in obj:
            row["held_out_by"] = obj["held_out_by"]
        subsets[row.get("held_out_by", row["set"])].append(row)
    reports = {}
    for subset, items in sorted(subsets.items()):
        metrics = summary(items)
        metrics["objects"] = len({r["category"] for r in items})
        by_type = collections.defaultdict(list)
        for row in items:
            by_type[row["type"]].append(row)
        reports[subset] = {
            "summary": metrics,
            "by_type": {name: summary(group) for name, group in sorted(by_type.items())},
        }
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("npy_dir")
    p.add_argument("--out", required=True, help="rows + summary (.json)")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--hoigen_raw_dir", type=Path, help="matching HOI-Gen export containing the original triangles")
    p.add_argument("--object_split", type=Path, help="HOI-Gen holdout manifest for coverage checks and split summaries")
    p.add_argument("--key", choices=("pred", "gt"), default="pred")
    args = p.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    groups = collections.defaultdict(list)
    for f in sorted(os.listdir(args.npy_dir)):
        info = parse(f)
        if info:
            groups[info["key"]].append((info["run"], f))
    if not groups:
        p.error("no inference windows found")
    if args.hoigen_raw_dir is None and (
        args.object_split or any(is_hoigen(parse(group[0][1])) for group in groups.values())
    ):
        p.error("HOI-Gen evaluation requires --hoigen_raw_dir for the matching export")
    expected = None
    if args.object_split:
        expected = split_windows(json.loads(args.object_split.read_text()))
        missing, extra = expected.keys() - groups.keys(), groups.keys() - expected.keys()
        if missing or extra:
            p.error(f"holdout coverage mismatch: {len(missing)} missing and {len(extra)} unexpected windows")
    jobs = [(args.npy_dir, [f for _, f in sorted(v)]) for _, v in sorted(groups.items())]
    runs = collections.Counter(len(j[1]) for j in jobs)
    print("%d windows in %s (runs per window: %s)" % (len(jobs), args.npy_dir, dict(runs)), flush=True)
    worker = partial(window, hoigen_raw_dir=args.hoigen_raw_dir, key=args.key)
    with Pool(args.workers, initializer=use_cpu_storage) as pool:
        rows = pool.map(worker, jobs, chunksize=1)
    res = {"npy_dir": args.npy_dir, "summary": summary(rows),
           "by_category": {c: summary([r for r in rows if r["category"] == c])
                           for c in sorted({r["category"] for r in rows})},
           "rows": rows}
    if args.hoigen_raw_dir is not None:
        res.update(hoigen_raw_dir=str(args.hoigen_raw_dir), geometry="hoigen_original_triangles",
                   open_mesh_penetration="opposite_ray_majority")
    if expected is not None:
        res.update(split_file=str(args.object_split), by_split=holdout_summary(rows, expected))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    output_path = Path(args.out)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    temporary.replace(output_path)
    printed = {name: report["summary"] for name, report in res["by_split"].items()} if expected else res["summary"]
    print(json.dumps(printed, indent=1))
    print("-> %s" % args.out)


if __name__ == "__main__":
    main()
