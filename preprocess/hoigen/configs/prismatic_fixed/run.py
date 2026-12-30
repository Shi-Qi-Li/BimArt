"""Launch a new fixed-budget training run from the BimArt root, then verify its checkpoints."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import yaml

HERE = Path("preprocess/hoigen/configs/prismatic_fixed")
TRAIN_SUFFIX = {"arctic": "_arctic", "prismatic": "", "prismatic_mixed": "_mixed", "hinge_mixed": "_mixed"}


def mixed_config(config, kind, scratch):
    # Materialize the same object frames as the original prismatic mix only for this job.
    if shutil.disk_usage(scratch).free < 65 * 2**30:
        raise RuntimeError(f"Need 65 GiB of free node scratch in {scratch} for ARCTIC")
    frames = Path("preprocess/hoigen/arctic_frames.json")
    reference = Path("data/arctic_processed_data")
    features = scratch/"arctic"
    subprocess.run([sys.executable, "-u", "preprocess/hoigen/arctic_frame.py",
                    "--raw_dir", "data/arctic_raw", "--ref_dir", str(reference),
                    "--frames_json", str(frames), "--out", str(features),
                    "--workers", os.environ.get("SLURM_CPUS_PER_TASK", "16")], check=True)
    rows = [json.loads(x) for x in (features/"features_report.jsonl").read_text().splitlines()]
    if len(rows)!=301 or not all("frames" in row and "error" not in row for row in rows):
        raise RuntimeError("Incomplete temporary ARCTIC conversion")
    assert json.loads(frames.read_text()) == json.loads((features/"arctic_frames.json").read_text())
    for key in ("hand", "obj"):
        pattern = f"*/*/*_processed_{key}_features.npy"
        expected = {p.relative_to(reference) for p in reference.glob(pattern)}
        actual = {p.relative_to(features) for p in features.glob(pattern) if p.stat().st_size}
        assert actual == expected and len(actual) == 301
    override = {"arctic_base_dir":str(features)}
    cfg = {"inherit":str(config), **({"data":override} if kind=="motion" else override)}
    local = scratch/"train.yaml"
    local.write_text(yaml.safe_dump(cfg))
    return local


def fit(config, kind, setting, target):
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook
    from preprocess.hoigen import run_bimart
    assert torch.cuda.is_available()
    print("CUDA device",torch.cuda.get_device_name(),flush=True)
    suffix = TRAIN_SUFFIX[setting]
    sys.argv = ["run_bimart.py", "train_"+kind+suffix, "--yaml_file", str(config)]
    step = 0
    def check_step(optimizer, args, kwargs):
        nonlocal step
        step += 1
        if step in (1, 20, 200, target) or step % 1000 == 0:
            grads = [p.grad for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
            norm = torch.stack([g.detach().norm() for g in grads]).norm().item()
            if not 0 <= norm < float("inf"):
                raise ValueError(f"Nonfinite gradient on update {step}")
            print(datetime.now(), "Update",step,"of",target,"gradient norm",norm,
                  "lr",optimizer.param_groups[0]["lr"],flush=True)
    with register_optimizer_step_post_hook(check_step):
        run_bimart.main()
    assert step==target, (step,target)


def verify(directory, kind, target):
    import torch
    for step in [*range(30000, target, 30000), target]:
        path = directory/("model_final.pth" if step==target else f"model_step_{step}.pth")
        state = torch.load(path,map_location="cpu",weights_only=False)
        assert state["lr_sched"]["last_epoch"]==step and state["model"]
        assert all(torch.isfinite(t).all().item() for t in state["model"].values())
        if kind=="motion":
            assert state["ema_stat_dict"]["optimization_step"]==step
        del state
    result = {"updates":target, "finite":True, "model":str(path),
              "verified_intermediate_steps":list(range(30000,target,30000))}
    (directory/"verified.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Verified", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("setting", choices=TRAIN_SUFFIX)
    parser.add_argument("kind", choices=("contact","motion"))
    args = parser.parse_args()
    setting, kind = args.setting, args.kind
    config = HERE/f"train_{kind}_{setting}.yaml"
    directory = Path("experiments")/f"{kind}_model_{setting}_fixed"
    target = 151400 if kind=="motion" else 151200
    if any(directory.glob("*.pth")):
        raise FileExistsError(f"Checkpoints already present in {directory}")
    if setting=="prismatic_mixed":
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"],prefix="balanced-arctic-") as tmp:
            fit(mixed_config(config,kind,Path(tmp)),kind,setting,target)
    else:
        fit(config,kind,setting,target)
    verify(directory,kind,target)


if __name__=="__main__":
    main()
