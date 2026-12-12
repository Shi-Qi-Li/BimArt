'''
Tables for the held-out object folds: the three arms of a fold (arctic, mixed, mixed_minus) and the "seen" reference
(ARCTIC alone with every object in training, restricted to the fold's objects), on the same test windows, matched by
window name. With --fold all, each arm's three folds are pooled (BimArt's 278 windows) against the seen run on all.

Two sources per run, whichever exist:
  * eval_windows.py rows of the full pipeline's outputs (experiments/<motion exp>/metrics/windows_<test dir>.json):
    Pen, Contact, Art (% of frames, pooled over windows as BimArt), Accel and APD (x100 as BimArt), and the distance
    of the hands to the real ones (cm);
  * eval_contact.py rows of the contact model alone (experiments/<contact exp>/metrics/contact_eval_<config>.json):
    IoU (mean and best sample), contact-centre error and spread (cm).
Each table compares runs on the windows all of them have. Differences to the fold's arctic arm come with a paired
bootstrap over windows (95% interval; ratio metrics re-pooled in every resample), and "gap closed" = (run - arctic) /
(seen - arctic): the share of what removing the objects cost that the run wins back.

    python preprocess/hoigen/folds_report.py --fold C            # -> experiments/folds_report/foldC_1sample.{md,json}
    python preprocess/hoigen/folds_report.py --fold all --samples 10
'''
import argparse
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.append(HERE)
import folds as F  # noqa: E402
import hoigen_utils as hu  # noqa: E402

# name, kind ("ratio": 100 * sum(num) / sum(den); "mean": scale * mean(field)), fields, scale, better
WINDOW_METRICS = [("Pen %", "ratio", ("pen", "frames"), 100, "lower"),
                  ("Contact %", "ratio", ("con", "mov"), 100, "higher"),
                  ("Art %", "ratio", ("art", "n_art"), 100, "higher"),
                  ("Accel", "mean", ("accel",), 100, "lower"),
                  ("APD", "mean", ("apd",), 100, "higher"),
                  ("Hand err cm", "mean", ("hand_err_cm",), 1, "lower")]
CONTACT_METRICS = [("IoU", "mean", ("iou_mean",), 1, "higher"),
                   ("IoU best", "mean", ("iou_best",), 1, "higher"),
                   ("Centre err cm", "mean", ("centre_cm",), 1, "lower"),
                   ("Spread cm", "mean", ("spread_cm",), 1, "higher")]
ARM_ORDER = list(F.ARMS) + [F.SEEN]
EXP = os.path.join(ROOT, "experiments")  # --experiments


def windows_file(fold, arm, samples):
    return os.path.join(EXP, F.exp_name("motion", fold, arm), "metrics",
                        "windows_%s.json" % os.path.basename(F.output_dir(fold, arm, samples)))


def contact_file(fold, arm):
    return os.path.join(EXP, F.exp_name("contact", fold, arm), "metrics", "contact_eval_%s.json"
                        % os.path.splitext(os.path.basename(F.config_path("bimart_inference", fold, arm)))[0])


def load_rows(path, objects):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = json.load(f)["rows"]
    return {r["key"]: r for r in rows if r["category"] in objects}


def gather(fold, samples, source):
    '''{arm: {window key: row}} for the arms (and seen) of a fold, or pooled over the folds ("all").'''
    folds = sorted(F.FAMILIES) if fold == "all" else [fold]
    held = {f: hu.load_fold(os.path.join(HERE, "folds", f + ".json"))["arctic_holdout"] for f in folds}
    path = (lambda f, a: windows_file(f, a, samples)) if source == "windows" else contact_file
    runs, missing = {}, []
    for arm in F.ARMS:
        parts = [load_rows(path(f, arm), held[f]) for f in folds]
        if all(p is not None for p in parts):
            runs[arm] = {k: v for p in parts for k, v in p.items()}
        else:
            missing += [path(f, arm) for f, p in zip(folds, parts) if p is None]
    seen = load_rows(path(F.SEEN, "arctic"), {o for f in folds for o in held[f]})
    if seen is not None:
        runs[F.SEEN] = seen
    else:
        missing.append(path(F.SEEN, "arctic"))
    return runs, missing, held


def metric(rows, idx, spec):
    '''spec over rows (list of dicts) at resampled indices idx (B, n) -> (B,) values.'''
    _, kind, fields, scale, _ = spec
    if kind == "ratio":
        num = np.array([r[fields[0]] for r in rows], float)[idx].sum(-1)
        den = np.array([r[fields[1]] for r in rows], float)[idx].sum(-1)
        return scale * num / np.maximum(den, 1e-12)
    v = np.array([np.nan if r.get(fields[0]) is None else r[fields[0]] for r in rows], float)[idx]
    with warnings.catch_warnings():  # a field no window has (APD of a 1-sample run): nan, the column is dropped
        warnings.simplefilter("ignore", RuntimeWarning)
        return scale * np.nanmean(v, -1)


def value(rows, spec):
    v = metric(rows, np.arange(len(rows))[None], spec)[0] if rows else np.nan
    return float(v) if np.isfinite(v) else None


def table(runs, specs, boot, seed=0):
    '''Values on the common windows, per run; differences to arctic with paired bootstrap; gap closed.'''
    keys = sorted(set.intersection(*[set(r) for r in runs.values()])) if runs else []
    out = {"windows": len(keys), "runs": {}, "vs_arctic": {}}
    if not keys:
        return out
    n = len(keys)
    idx = np.random.default_rng(seed).integers(0, n, (boot, n))
    rows = {a: [runs[a][k] for k in keys] for a in runs}
    for a, rs in rows.items():
        out["runs"][a] = {s[0]: value(rs, s) for s in specs}
    if "arctic" in rows:
        for a in rows:
            if a == "arctic":
                continue
            out["vs_arctic"][a] = {}
            for s in specs:
                if out["runs"][a][s[0]] is None or out["runs"]["arctic"][s[0]] is None:
                    continue
                d = metric(rows[a], idx, s) - metric(rows["arctic"], idx, s)
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                diff = out["runs"][a][s[0]] - out["runs"]["arctic"][s[0]]
                rec = {"diff": diff, "ci": [float(lo), float(hi)]}
                if F.SEEN in rows and a != F.SEEN and out["runs"][F.SEEN][s[0]] is not None:
                    gap = out["runs"][F.SEEN][s[0]] - out["runs"]["arctic"][s[0]]
                    rec["gap_closed"] = diff / gap if abs(gap) > 1e-12 else None
                out["vs_arctic"][a][s[0]] = rec
    out["by_category"] = {}
    for c in sorted({runs[a][k]["category"] for a in runs for k in keys}):
        sub = {a: [r for r in rs if r["category"] == c] for a, rs in rows.items()}
        out["by_category"][c] = {"windows": len(sub[next(iter(sub))]),
                                 "runs": {a: {s[0]: value(rs, s) for s in specs} for a, rs in sub.items()}}
    return out


def fmt(v, nd=3):
    return "-" if v is None else ("%.*f" % (nd, v))


def markdown(title, t, specs):
    if not t["runs"]:
        return "### %s\n\nno runs found\n" % title
    arms = [a for a in ARM_ORDER if a in t["runs"]]
    names = [s[0] for s in specs if any(t["runs"][a][s[0]] is not None for a in arms)]
    lines = ["### %s (%d windows)" % (title, t["windows"]), "",
             "| run | " + " | ".join("%s (%s)" % (n, next(s[4] for s in specs if s[0] == n)) for n in names) + " |",
             "|---|" + "---|" * len(names)]
    for a in arms:
        lines.append("| %s | " % a + " | ".join(fmt(t["runs"][a][n]) for n in names) + " |")
    if t["vs_arctic"]:
        lines += ["", "Difference to arctic [95% paired bootstrap]; gap closed = share of (seen - arctic)", "",
                  "| run | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for a in arms:
            if a not in t["vs_arctic"]:
                continue
            cells = []
            for n in names:
                r = t["vs_arctic"][a].get(n)
                if r is None:
                    cells.append("-")
                    continue
                c = "%+.3f [%+.3f, %+.3f]" % (r["diff"], *r["ci"])
                if r.get("gap_closed") is not None:
                    c += ", gap %.0f%%" % (100 * r["gap_closed"])
                cells.append(c)
            lines.append("| %s | " % a + " | ".join(cells) + " |")
    lines += ["", "Per object", "", "| object | run | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for c, v in t["by_category"].items():
        for a in arms:
            lines.append("| %s (%d) | %s | " % (c, v["windows"], a) + " | ".join(fmt(v["runs"][a][n]) for n in names) + " |")
    return "\n".join(lines) + "\n"


def main():
    global EXP
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fold", required=True, choices=sorted(F.FAMILIES) + ["all"])
    p.add_argument("--samples", type=int, default=1, choices=F.SAMPLES, help="which inference outputs (1 or 10)")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--experiments", default=EXP, help="where the runs' folders are")
    p.add_argument("--out_dir", default=None, help="default: <experiments>/folds_report")
    args = p.parse_args()
    EXP = os.path.abspath(args.experiments)
    args.out_dir = args.out_dir or os.path.join(EXP, "folds_report")
    res, md = {"fold": args.fold, "samples": args.samples}, []
    for source, specs, title in (("windows", WINDOW_METRICS, "Full pipeline (BimArt metrics)"),
                                 ("contact", CONTACT_METRICS, "Contact model alone")):
        runs, missing, held = gather(args.fold, args.samples, source)
        t = table(runs, specs, args.boot)
        res[source] = dict(t, missing=missing)
        md.append(markdown("%s, fold %s, held out %s" % (title, args.fold, sorted(o for v in held.values() for o in v)),
                           t, specs))
        if missing:
            md.append("missing (not in the table): " + ", ".join(os.path.relpath(m, EXP) for m in missing) + "\n")
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, "fold%s_%dsample%s" % (args.fold, args.samples, "s" if args.samples > 1 else ""))
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1)
    with open(stem + ".md", "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print("-> %s.{md,json}" % stem)


if __name__ == "__main__":
    main()
