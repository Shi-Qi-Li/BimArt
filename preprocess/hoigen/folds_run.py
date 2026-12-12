'''
Every step of the held-out object experiment (folds.py), as commands: printed by default, run with --run. From the
BimArt root, in bimart_env (the data step also needs the `art` env, so it is only printed).

    python preprocess/hoigen/folds_run.py plan --fold C          # all steps for fold C and the seen reference, in order
    python preprocess/hoigen/folds_run.py data                   # rebuild the gravity-frame data (print only)
    python preprocess/hoigen/folds_run.py stats --fold C --run   # the stats of the fold's three arms
    python preprocess/hoigen/folds_run.py train --fold C --arm arctic --model contact --gpu 3 --run
    python preprocess/hoigen/folds_run.py eval_contact --fold C --gpu 0 --run        # contact models alone, minutes
    python preprocess/hoigen/folds_run.py infer --fold C --arm mixed --samples 10 --gpus 0 1 2 3 --run
    python preprocess/hoigen/folds_run.py eval --fold C --samples 10 --run           # per-window BimArt metrics
    python preprocess/hoigen/folds_run.py report --fold C --samples 10 --run         # tables, paired comparisons

--fold is A, B, C or seen (the reference: ARCTIC alone with every object, one arm); --arm is arctic, mixed,
mixed_minus or all (default: every arm of the fold). train --run starts one training in the background (setsid
nohup, log experiments/<exp>/train.log, launch.json beside it) and refuses when the model exists or the same
config is already training. Train one model at a time on this machine: two BimArt trainings at once filled
/dev/shm on 2026-12-02 and took the server down. The other steps run in the foreground.

Order per fold: stats, contact models (eval_contact checks them in minutes), motion models, inference (1 sample:
Pen / Contact / Art / Accel; 10 samples: + APD), eval, report. The seen reference is trained once and serves all folds.
'''
import argparse
import datetime
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.append(HERE)
import folds as F  # noqa: E402

PY = "python"
H = "preprocess/hoigen"


def arms_of(fold, arm):
    if fold == F.SEEN:
        return ["arctic"]
    return list(F.ARMS) if arm == "all" else [arm]


def data_cmds():
    return [
        "conda activate art",
        "%s %s/export.py --workers 48            # gravity frame (the default); data/hoigen_raw" % (PY, H),
        "conda activate bimart_env",
        "%s %s/features.py --workers 48          # data/hoigen_processed_data (108 GB)" % (PY, H),
        "%s %s/arctic_frame.py --workers 24      # data/arctic_processed_data_gravity (56 GB)" % (PY, H),
        "%s %s/check.py --arctic box/s01/box_grab_01 laptop/s10/laptop_use_01 --base_dir data/hoigen_processed_data "
        "--frames --opening" % (PY, H),
        "%s %s/folds.py check" % (PY, H),
    ]


def stats_cmds(fold):
    base = "%s %s/stats.py --workers 48 --arctic_dir %s" % (PY, H, F.ARCTIC_GRAVITY)
    fold_arg = "" if fold == F.SEEN else " --fold %s/folds/%s.json" % (H, fold)
    out = []
    for arm in arms_of(fold, "all"):
        if arm == "arctic":
            out.append('%s --base_dir "" --no-shared_translation_std%s --out_dir %s'
                       % (base, fold_arg, F.stats_dir(fold, arm)))
        else:
            out.append("%s --base_dir %s%s%s --out_dir %s" % (base, F.HOIGEN, fold_arg,
                                                               " --fold_exclude_near" if arm == "mixed_minus" else "",
                                                               F.stats_dir(fold, arm)))
    return out


def train_cmd(fold, arm, model, gpu):
    mode = "train_%s_%s" % (model, "arctic" if arm == "arctic" else "mixed")
    return "CUDA_VISIBLE_DEVICES=%s %s %s/run_bimart.py %s --yaml_file %s" % (
        gpu, PY, H, mode, F.config_path("train_" + model, fold, arm))


def eval_contact_cmd(fold, arm, gpu, samples):
    return "%s %s/eval_contact.py --config %s --gpu %s --samples %d" % (
        PY, H, F.config_path("bimart_inference", fold, arm), gpu, samples)


def infer_cmd(fold, arm, samples, gpus, procs):
    return "%s %s/infer_parallel.py --config_file %s --gpus %s --procs_per_gpu %d" % (
        PY, H, F.config_path("bimart_inference", fold, arm, samples), " ".join(gpus), procs)


def windows_json(fold, arm, samples):
    out = F.output_dir(fold, arm, samples)
    return "experiments/%s/metrics/windows_%s.json" % (F.exp_name("motion", fold, arm), os.path.basename(out))


def eval_cmd(fold, arm, samples):
    return "%s %s/eval_windows.py %s --out %s --workers 32" % (
        PY, H, F.output_dir(fold, arm, samples), windows_json(fold, arm, samples))


def report_cmd(fold, samples):
    return "%s %s/folds_report.py --fold %s --samples %d" % (PY, H, fold, samples)


def plan(fold, gpu, gpus):
    steps = [("rebuild the gravity data once (see `data`)", [])]
    steps.append(("stats", stats_cmds(fold) + ([] if fold == F.SEEN else stats_cmds(F.SEEN))))
    runs = [(fold, a) for a in arms_of(fold, "all")] + ([] if fold == F.SEEN else [(F.SEEN, "arctic")])
    steps.append(("contact models, one at a time (seen: once for all folds)",
                  [train_cmd(f, a, "contact", gpu) for f, a in runs]))
    steps.append(("contact models alone on the test windows (minutes)",
                  [eval_contact_cmd(f, a, gpu, 10) for f, a in runs]))
    steps.append(("motion models, one at a time", [train_cmd(f, a, "motion", gpu) for f, a in runs]))
    steps.append(("inference, 1 and 10 samples per window",
                  [infer_cmd(f, a, s, gpus, 4) for s in F.SAMPLES for f, a in runs]))
    steps.append(("per-window metrics", [eval_cmd(f, a, s) for s in F.SAMPLES for f, a in runs]))
    steps.append(("report", [report_cmd(fold if fold != F.SEEN else "all", s) for s in F.SAMPLES]))
    return steps


def need(paths):
    missing = [p for p in paths if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        sys.exit("missing: %s" % ", ".join(missing))


def run_fg(cmds):
    for c in cmds:
        print("$ " + c, flush=True)
        code = subprocess.call(c, shell=True, cwd=ROOT)
        if code:
            sys.exit("failed (%d): %s" % (code, c))


def launch_train(fold, arm, model, gpu, force):
    exp = F.exp_name(model, fold, arm)
    exp_dir = os.path.join(ROOT, "experiments", exp)
    cfg = F.config_path("train_" + model, fold, arm)
    stats = os.path.join(F.stats_dir(fold, arm), "%s_norm_stats.pkl" % model)
    need([cfg, stats, F.ARCTIC_GRAVITY] + ([] if arm == "arctic" else [F.HOIGEN]))
    if os.path.exists(os.path.join(exp_dir, "model_final.pth")) and not force:
        sys.exit("%s already has model_final.pth (--force to train again)" % exp)
    busy = subprocess.run(["pgrep", "-af", "run_bimart.py train_"], capture_output=True, text=True).stdout.strip()
    if cfg in busy:
        sys.exit("already training with %s:\n%s" % (cfg, busy))
    if busy:
        print("WARNING: another BimArt training is running (two at once filled /dev/shm on 2026-12-02):\n" + busy)
    os.makedirs(exp_dir, exist_ok=True)
    cmd = train_cmd(fold, arm, model, gpu)
    log = os.path.join(exp_dir, "train.log")
    with open(log, "a") as lf:
        proc = subprocess.Popen(["setsid", "nohup", "bash", "-c", cmd], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
    info = {"command": cmd, "pid": proc.pid, "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "config": cfg, "stats": stats, "log": os.path.relpath(log, ROOT)}
    with open(os.path.join(exp_dir, "launch.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("started %s: pid %d (process group), log %s" % (exp, proc.pid, os.path.relpath(log, ROOT)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["plan", "data", "stats", "train", "eval_contact", "infer", "eval", "report"])
    p.add_argument("--fold", choices=sorted(F.FAMILIES) + [F.SEEN, "all"], default=None)
    p.add_argument("--arm", choices=list(F.ARMS) + ["all"], default="all")
    p.add_argument("--model", choices=["contact", "motion"])
    p.add_argument("--samples", type=int, choices=F.SAMPLES, default=None)
    p.add_argument("--gpu", default="0", help="train / eval_contact")
    p.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3"], help="infer")
    p.add_argument("--procs_per_gpu", type=int, default=4)
    p.add_argument("--run", action="store_true", help="run the commands (default: print them)")
    p.add_argument("--force", action="store_true", help="train even if the model exists")
    args = p.parse_args()
    os.chdir(ROOT)
    if args.step == "data":
        print("\n".join(data_cmds()))
        return
    if args.fold is None:
        p.error("--fold is needed")
    if args.fold == "all" and args.step != "report":
        p.error("--fold all is for report only")
    if args.step == "plan":
        for title, cmds in plan(args.fold, args.gpu, args.gpus):
            print("# " + title)
            for c in cmds:
                print(c)
            print()
        return
    arms = arms_of(args.fold, args.arm) if args.fold != "all" else []
    if args.step == "stats":
        cmds = stats_cmds(args.fold)
        cmds = [c for c, a in zip(cmds, arms_of(args.fold, "all")) if a in arms]
        if args.run:
            need([F.ARCTIC_GRAVITY] + ([F.HOIGEN] if any(a != "arctic" for a in arms) else []))
            run_fg(cmds)
        else:
            print("\n".join(cmds))
    elif args.step == "train":
        if not args.model or args.arm == "all" and args.fold != F.SEEN:
            p.error("train takes one --arm and a --model")
        if args.run:
            launch_train(args.fold, arms[0], args.model, args.gpu, args.force)
        else:
            print(train_cmd(args.fold, arms[0], args.model, args.gpu))
    elif args.step == "eval_contact":
        cmds = [eval_contact_cmd(args.fold, a, args.gpu, args.samples or 10) for a in arms]
        run_fg(cmds) if args.run else print("\n".join(cmds))
    elif args.step == "infer":
        cmds = [infer_cmd(args.fold, a, args.samples or 1, args.gpus, args.procs_per_gpu) for a in arms]
        run_fg(cmds) if args.run else print("\n".join(cmds))
    elif args.step == "eval":
        cmds = [eval_cmd(args.fold, a, args.samples or 1) for a in arms]
        run_fg(cmds) if args.run else print("\n".join(cmds))
    elif args.step == "report":
        cmds = [report_cmd(args.fold if args.fold != F.SEEN else "all", args.samples or 1)]
        run_fg(cmds) if args.run else print("\n".join(cmds))


if __name__ == "__main__":
    main()
