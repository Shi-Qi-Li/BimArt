'''
BimArt's metrics per window, on inference outputs (<npy_dir>/<seq>_<subject>_<start>_batch<b>_run<i>_kp.npy), so a
report can break them down by object and compare runs window by window. Same definitions as
quant_eval/bimart_metrics.py (utils/metric_util.py, unchanged code where it can be called):

  * pen      frames where some hand vertex is more than 1 cm inside the object (pysdf), of all frames;
  * contact  frames where the object moves (some vertex > 1e-5 m to the next frame) and some hand vertex is within
             5 mm of it or inside, of those moving frames (the last frame never counts);
  * art      frames where the articulation angle changes by more than 0.001 rad and some hand vertex is within 5 mm
             of the moving part (rebuilt by ArtiContactPercentageMetric.filter_and_reconstruct_mesh), of those frames;
  * accel    mean norm of the hands' vertex accelerations (JitterMetric);
  * apd      mean pairwise distance between the window's samples (APDMetric), with two or more runs.

Pen, contact, art and accel use run 0. BimArt's script uses, per window, the first run the directory listing returns:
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
import re
import sys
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


def window(job):
    '''One window: its run files (sorted by run) -> row.'''
    import trimesh
    from pysdf import SDF
    from utils import metric_util
    npy_dir, files = job
    info = parse(files[0])
    runs = [np.load(os.path.join(npy_dir, f), allow_pickle=True).item() for f in files]
    d = runs[0]
    ov, faces = d["obj_verts"].squeeze(), d["obj_faces"]
    parts, states = d["obj_parts"].squeeze(), np.asarray(d["obj_gt_states"]).squeeze(0)
    L, R = hands(d, "pred")
    H = np.concatenate([L, R], axis=1)
    nL = L.shape[1]
    T = ov.shape[0]
    arti = metric_util.ArtiContactPercentageMetric()
    pen = mov = con = n_art = art = artL = artR = 0
    for i in range(T):
        sdf = SDF(ov[i], faces)(H[i])
        pen += int(np.max(sdf) > PEN_THRES)
        if i < T - 1 and np.max(np.abs(ov[i + 1] - ov[i])) > MOVE_TOL:
            mov += 1
            con += int(np.max(sdf) > CONTACT_THRES)
        if i < T - 1 and np.sum(np.abs(states[i + 1, 0] - states[i, 0])) > ART_TOL:
            n_art += 1
            mv, mf = arti.filter_and_reconstruct_mesh(ov[i], faces, parts)
            tm = trimesh.Trimesh(vertices=mv, faces=mf)
            s = SDF(tm.vertices, tm.faces)(H[i])
            art += int(np.max(s) > CONTACT_THRES)
            artL += int(np.max(s[:nL]) > CONTACT_THRES)
            artR += int(np.max(s[nL:]) > CONTACT_THRES)
    row = dict(info, run=None, batch=info["batch"], runs=len(runs), frames=T, pen=pen, mov=mov, con=con, n_art=n_art,
               art=art, art_left=artL, art_right=artR,
               accel=float(metric_util.JitterMetric().compute_jitter(H)),
               angle_range=float(states[:, 0].max() - states[:, 0].min()),
               travel_m=float(np.linalg.norm(states[:, 4:] - states[0, 4:], axis=1).max()))
    if len(runs) > 1:
        P = np.stack([np.concatenate(hands(r, "pred"), axis=1) for r in runs])
        row["apd"] = float(metric_util.APDMetric().compute_apd_large(P))
    if "gt" in d:
        G = np.concatenate(hands(d, "gt"), axis=1)
        err = [100 * float(np.linalg.norm(np.concatenate(hands(r, "pred"), axis=1) - G, axis=-1).mean()) for r in runs]
        row["hand_err_cm"], row["hand_err_best_cm"] = err[0], min(err)
    return row


def summary(rows):
    '''Pooled as BimArt: frame counts summed over windows; accel and apd averaged over windows, x100.'''
    s = lambda k: sum(r[k] for r in rows)  # noqa: E731
    pct = lambda a, b: float("%.5g" % (100.0 * s(a) / s(b))) if s(b) else None  # noqa: E731
    apd = [r["apd"] for r in rows if "apd" in r]
    out = {"windows": len(rows), "Penetration_1cm": pct("pen", "frames"), "Contact": pct("con", "mov"),
           "Articulation": pct("art", "n_art"), "Accel": float("%.5g" % (100 * np.mean([r["accel"] for r in rows]))),
           "APD_multi": float("%.5g" % (100 * np.mean(apd))) if apd else None}
    if all("hand_err_cm" in r for r in rows):
        out["hand_err_cm"] = float(np.mean([r["hand_err_cm"] for r in rows]))
        out["hand_err_best_cm"] = float(np.mean([r["hand_err_best_cm"] for r in rows]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("npy_dir")
    p.add_argument("--out", required=True, help="rows + summary (.json)")
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    groups = collections.defaultdict(list)
    for f in sorted(os.listdir(args.npy_dir)):
        info = parse(f)
        if info:
            groups[info["key"]].append((info["run"], f))
    jobs = [(args.npy_dir, [f for _, f in sorted(v)]) for _, v in sorted(groups.items())]
    runs = collections.Counter(len(j[1]) for j in jobs)
    print("%d windows in %s (runs per window: %s)" % (len(jobs), args.npy_dir, dict(runs)), flush=True)
    with Pool(args.workers) as pool:
        rows = pool.map(window, jobs, chunksize=1)
    res = {"npy_dir": args.npy_dir, "summary": summary(rows),
           "by_category": {c: summary([r for r in rows if r["category"] == c])
                           for c in sorted({r["category"] for r in rows})},
           "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["summary"], indent=1))
    print("-> %s" % args.out)


if __name__ == "__main__":
    main()
