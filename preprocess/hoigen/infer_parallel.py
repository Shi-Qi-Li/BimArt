'''
BimArt's inference on ARCTIC's test windows, split over several GPU processes. Each worker runs BimArt's own,
unmodified inference/bimart_inference.py (through run_bimart.py infer_arctic) on a shard of the 278 windows. From
the BimArt root, in `bimart_env`:

    python preprocess/hoigen/infer_parallel.py --config_file experiments/motion_model_mixed/inference_arctic.yaml \
           --gpus 0 1 2 3 --procs_per_gpu 4

How a worker gets its shard without changing BimArt: InferenceModule skips every window whose filename differs from
its target_filename (one comparison per window, in window order). The worker hands it a ShardTarget instead of a
name, which "equals" only the windows of its shard (global window index b, as in BimArt's output names
<filename>_batch<b>_run<i>_kp.npy, with b % N == k) whose output does not exist yet. So:
  * output names, folders and contents are exactly those of one sequential bimart_inference.py run;
  * each window is seeded with its index b (torch, numpy, random) just before it runs, so its sample does not
    depend on the number of workers or on which windows ran before;
  * a rerun of the same command skips finished windows (resumable).
When start_sample is positive, each missing sample in the configured range has its own window-and-run seed.
--mode infer_hoigen runs run_bimart.py infer_hoigen instead: the chosen test windows of a hoi_gen object split.
Worker logs: <save_dir>/logs_infer_parallel/worker_<k>.log. Then score as usual:
    python quant_eval/bimart_metrics.py --experiment_dir <save_dir>/ --npy_dir eval_output/test_inference
'''
import argparse
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SHARD_ENV = "HOIGEN_INFER_SHARD"   # "k/N", set by the launcher for each worker


def seed_rng(seed):
    import numpy as np
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


class ShardTarget:
    '''Stands in for InferenceModule.target_filename (see the module doc).'''

    def __init__(self, k, n, out_dir, n_sample=1, start_sample=0):
        self.k, self.n, self.out_dir, self.n_sample = k, n, out_dir, n_sample
        self.start_sample = start_sample
        self.b = -1   # global window index: one comparison per window, in window order
        self.ran, self.skipped = 0, 0

    def sample_done(self, filename, b, run):
        return os.path.isfile(os.path.join(self.out_dir, "%s_batch%d_run%d_kp.npy" % (filename, b, run)))

    def done(self, filename, b):
        return all(self.sample_done(filename, b, i) for i in range(self.start_sample, self.n_sample))

    def pending_samples(self, filename, b):
        for run in range(self.start_sample, self.n_sample):
            if self.sample_done(filename, b, run):
                continue
            seed = (run << 20) + b
            seed_rng(seed)
            print("[shard %d/%d] window %d, run %d, seed %d" % (self.k, self.n, b, run, seed), flush=True)
            yield run

    def __ne__(self, filename):
        self.b += 1
        if self.b % self.n != self.k:
            return True
        if self.done(filename, self.b):
            self.skipped += 1
            return True
        if self.start_sample == 0:
            seed_rng(self.b)
        self.ran += 1
        print("[shard %d/%d] window %d (%s)" % (self.k, self.n, self.b, filename), flush=True)
        return False

    def __eq__(self, filename):
        return not self.__ne__(filename)

    __hash__ = object.__hash__

    def __repr__(self):
        return "ShardTarget(%d/%d)" % (self.k, self.n)


def install_shard(config_file):
    '''Called by run_bimart.py infer_arctic when SHARD_ENV is set: InferenceModule gets a ShardTarget.'''
    from utils import yaml_util
    from inference import inference_module
    k, n = map(int, os.environ[SHARD_ENV].split("/"))
    cfg = yaml_util.load_yaml(config_file)
    out_dir = os.path.join(cfg["save_root_dir"], cfg["exp_name"], "eval_output", "test_%s" % cfg["viz"]["viz_prefix"])
    target = ShardTarget(k, n, out_dir, n_sample=cfg["test"]["n_sample"], start_sample=cfg["test"]["start_sample"])
    cls = inference_module.InferenceModule
    init = cls.__init__

    def __init__(self, *args, **kwargs):
        kwargs["target_filename"] = target
        if target.start_sample > 0:
            kwargs["sample_schedule"] = target.pending_samples
        init(self, *args, **kwargs)
    cls.__init__ = __init__
    import atexit
    atexit.register(lambda: print("[shard %d/%d] ran %d windows, skipped %d finished" % (k, n, target.ran, target.skipped),
                                  flush=True))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config_file", required=True, help="BimArt inference config (as for run_bimart.py infer_arctic)")
    p.add_argument("--mode", default="infer_arctic", choices=["infer_arctic", "infer_hoigen"],
                   help="run_bimart.py mode of the workers: ARCTIC's test windows, or a hoi_gen object split's")
    p.add_argument("--gpus", nargs="+", default=["0"])
    p.add_argument("--procs_per_gpu", type=int, default=4, help="H100: 1 -> 1x, 2 -> 1.15x, 4 -> ~1.4x throughput")
    p.add_argument("--threads", type=int, default=4, help="CPU threads per worker")
    args = p.parse_args()
    if os.path.abspath(os.getcwd()) != ROOT:
        sys.exit("run from the BimArt root (%s)" % ROOT)
    sys.path.insert(0, ROOT)
    from utils import yaml_util
    cfg = yaml_util.load_yaml(args.config_file)
    save_dir = os.path.join(cfg["save_root_dir"], cfg["exp_name"])
    log_dir = os.path.join(save_dir, "logs_infer_parallel")
    os.makedirs(log_dir, exist_ok=True)
    n = len(args.gpus) * args.procs_per_gpu
    procs = []
    for k in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpus[k % len(args.gpus)]), **{SHARD_ENV: "%d/%d" % (k, n)},
                   OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
        log = open(os.path.join(log_dir, "worker_%d.log" % k), "a")
        procs.append(subprocess.Popen([sys.executable, os.path.join(HERE, "run_bimart.py"), args.mode,
                                       "--config_file", args.config_file], env=env, stdout=log, stderr=subprocess.STDOUT))
    print("%d workers on GPUs %s, logs in %s" % (n, " ".join(args.gpus), log_dir), flush=True)
    t0 = time.time()
    codes = [pr.wait() for pr in procs]
    out_dir = os.path.join(save_dir, "eval_output", "test_%s" % cfg["viz"]["viz_prefix"])
    n_out = len([f for f in os.listdir(out_dir) if f.endswith("_kp.npy")]) if os.path.isdir(out_dir) else 0
    print("workers finished in %.1f h, exit codes %s; %d outputs in %s" % ((time.time() - t0) / 3600, codes, n_out, out_dir))
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
