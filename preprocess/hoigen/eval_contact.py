'''
The contact model alone (no motion model, no MANO fit) on an inference config's test windows, scored against the real
contact: the quick check of a contact model before training the motion model on top of it. Minutes on one GPU.

Windows and inputs are the inference pipeline's own: BimArt's MotionDataset test windows of the config (with its
fold, if any: data.set_fold), and the contact model gets the window's object features and global states normalized
with its own stats, as contact_prior/contact_inf_module.py does after un-normalizing the motion stats. N samples per
window (seeded 0..N-1, same noise for every model on the same windows). Contact = the 1,024 object points (512 per
part) within 1 cm of a hand, per hand. Per window:

  * iou_mean / iou_best   IoU of the predicted and the real contact regions, mean over hands and frames with any
                          contact; mean over samples / best sample;
  * centre_cm             distance between the predicted and the real contact centres (frames where both touch),
                          mean over samples;
  * spread_cm             how far apart the samples' contact centres lie: mean pairwise distance (every 4th frame,
                          per hand, samples that touch), the contact model's share of BimArt's multimodality;
  * touch_agree           share of (hand, frame) where the sample and the real data agree on whether the hand touches.

Run in bimart_env from the BimArt root:

    python preprocess/hoigen/eval_contact.py --config preprocess/hoigen/configs/folds/bimart_inference_foldC_mixed.yaml \
           --gpu 0 --samples 10    # -> experiments/contact_model_foldC_mixed/metrics/contact_eval_<config name>.json
'''
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CONTACT_M = 0.01
PH = 64


def load_contact(ccfg, dev):
    import pickle
    import torch
    from contact_prior.contact_prior_util import load_contact_module, load_noise_scheduler
    ckpt = os.path.join(ccfg["save_root_dir"], ccfg["exp_name"], ccfg["pretrained_model_path"])
    cfg = dict(ccfg, load_pretrained=False)
    model, _, _ = load_contact_module(cfg, dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev)["model"])
    model.eval()
    with open(ccfg["stat_dict_path"], "rb") as f:
        st = pickle.load(f)
    st = {k: {s: torch.as_tensor(np.asarray(v[s], np.float32), device=dev) for s in ("mean", "std")} for k, v in st.items()}
    return model, load_noise_scheduler(cfg), cfg, st, ckpt


def sample(model, sched, cfg, st, W, seed, dev, batch=64):
    '''Contact distances (unnormalized, m) for every window, one sample, (N, 64, 2048).'''
    import torch
    obj = torch.as_tensor(np.stack([w["object"] for w in W]), dtype=torch.float32, device=dev)
    gs = torch.as_tensor(np.stack([w["global_states"] for w in W]), dtype=torch.float32, device=dev)
    obs = {"obj_feat": (obj - st["obj_feat"]["mean"]) / (st["obj_feat"]["std"] + 1e-10),
           "curr_global_states": (gs - st["curr_global_states"]["mean"]) / (st["curr_global_states"]["std"] + 1e-10)}
    g = torch.Generator().manual_seed(seed)
    out = []
    with torch.no_grad():
        for i in range(0, len(W), batch):
            o = {k: v[i:i + batch] for k, v in obs.items()}
            x = torch.randn((o["obj_feat"].shape[0], PH, st["action"]["mean"].shape[-1]), generator=g).to(dev)
            sched.set_timesteps(cfg["num_timesteps"])
            for k in sched.timesteps:
                x = sched.step(model_output=model(sample=x, timestep=k, obj_feat=o["obj_feat"], global_cond=o),
                               timestep=k, sample=x).prev_sample
            out.append(x * (st["action"]["std"] + 1e-10) + st["action"]["mean"])
    return torch.cat(out).cpu().numpy()


def points(w, bps):
    '''The 1,024 object points of each frame in the template frame (m): basis points + offsets, / scale.'''
    return (bps[None] + w["object"].reshape(PH, -1, 3)) / w["global_states"][:, 6][:, None, None]


def score(S, w, bps):
    '''S: (n, 64, 2048) samples of one window -> metrics.'''
    g = w["contact_points"] < CONTACT_M
    pts = points(w, bps)
    n_pts = pts.shape[1]
    hands = (slice(0, n_pts), slice(n_pts, 2 * n_pts))
    ious, cens, agree = [], [], []
    for s in S:
        p = s < CONTACT_M
        iou, cen = [], []
        for hs in hands:
            u, i = (p[:, hs] | g[:, hs]).sum(1), (p[:, hs] & g[:, hs]).sum(1)
            iou += list(np.where(u > 0, i / np.maximum(u, 1), np.nan))
            for t in range(PH):
                if p[t, hs].any() and g[t, hs].any():
                    cen.append(np.linalg.norm(pts[t][p[t, hs]].mean(0) - pts[t][g[t, hs]].mean(0)))
            agree.append(np.mean(p[:, hs].any(1) == g[:, hs].any(1)))
        iou = np.asarray(iou, float)
        ious.append(np.nanmean(iou) if np.isfinite(iou).any() else np.nan)
        cens.append(100 * np.mean(cen) if cen else np.nan)
    D = []
    for hs in hands:
        for t in range(0, PH, 4):
            c = S[:, t, hs] < CONTACT_M
            has = c.any(1)
            if has.sum() >= 2:
                m = np.stack([pts[t][k].mean(0) for k in c[has]])
                D.append(100 * np.linalg.norm(m[:, None] - m[None], axis=-1).sum() / (len(m) * (len(m) - 1)))
    nan = lambda v: float(np.nanmean(v)) if np.isfinite(v).any() else None  # noqa: E731
    return {"iou_mean": nan(np.asarray(ious)), "iou_best": float(np.nanmax(ious)) if np.isfinite(ious).any() else None,
            "centre_cm": nan(np.asarray(cens)), "spread_cm": float(np.mean(D)) if D else None,
            "touch_agree": float(np.mean(agree))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="BimArt inference config (its windows, fold and contact model)")
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--gpu", default="0")
    p.add_argument("--out", default=None, help="default: experiments/<contact exp>/metrics/contact_eval_<config>.json")
    args = p.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    import torch
    from utils import yaml_util
    from preprocess.hoigen import data
    torch.set_num_threads(8)
    dev = "cuda:%s" % args.gpu
    cfg = yaml_util.load_yaml(args.config)
    ccfg = yaml_util.load_yaml(cfg["test"]["contact_config_file"])
    data.set_fold(cfg)
    ds = data.ArcticFrameMotionDataset(cfg, "test", return_aux_info=False)
    bps = np.load("assets/bps_normalized_part_based.npy")
    bps = np.concatenate([bps, bps])  # 512 basis points, for the moving part, then the fixed part
    W, meta = [], []
    for ix in ds.indices:
        s, fi = ix["subsequence_idx"], ix["file_idx"]
        d = ds.subsample(s, s + PH, ix["filename"], ds.process_data_all[fi], ds.obj_process_data_all[fi])
        W.append(d["obs"])
        seq = ix["filename"]
        meta.append({"key": "%s_%s_%d" % (seq, ix["subject_name"], s), "seq": seq, "category": seq.split("_")[0],
                     "kind": seq.split("_")[1], "subject": ix["subject_name"], "start": int(s)})
    model, sched, ncfg, st, ckpt = load_contact(ccfg, dev)
    print("%d windows, contact model %s, %d samples" % (len(W), ckpt, args.samples), flush=True)
    S = np.stack([sample(model, sched, ncfg, st, W, k, dev) for k in range(args.samples)])  # (n, N, 64, 2048)
    rows = [dict(m, **score(S[:, i], w, bps)) for i, (m, w) in enumerate(zip(meta, W))]

    def summ(rs):
        out = {"windows": len(rs)}
        for k in ("iou_mean", "iou_best", "centre_cm", "spread_cm", "touch_agree"):
            v = [r[k] for r in rs if r[k] is not None]
            out[k] = float(np.mean(v)) if v else None
        return out
    res = {"config": args.config, "contact_model": ckpt, "fold": data.FOLD["path"], "samples": args.samples,
           "summary": summ(rows), "by_category": {c: summ([r for r in rows if r["category"] == c])
                                                  for c in sorted({r["category"] for r in rows})}, "rows": rows}
    out = args.out or os.path.join(ccfg["save_root_dir"], ccfg["exp_name"], "metrics",
                                   "contact_eval_%s.json" % os.path.splitext(os.path.basename(args.config))[0])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["summary"], indent=1))
    for c, v in res["by_category"].items():
        print("%-16s %s" % (c, ", ".join("%s %.3f" % (k, x) for k, x in v.items() if k != "windows" and x is not None)))
    print("-> %s" % out)


if __name__ == "__main__":
    main()
