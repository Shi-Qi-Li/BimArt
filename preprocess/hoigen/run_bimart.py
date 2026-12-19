'''
Run BimArt's own, unmodified scripts on the converted data. From the BimArt root, in `bimart_env`:

    # train on hoi_gen (preprocess/hoigen/data.py's datasets)
    python preprocess/hoigen/run_bimart.py train_motion  --yaml_file preprocess/hoigen/configs/train_motion_hoigen.yaml
    python preprocess/hoigen/run_bimart.py train_contact --yaml_file preprocess/hoigen/configs/train_contact_hoigen.yaml

    # ARCTIC re-framed by arctic_frame.py (gravity template frame, data/arctic_processed_data_gravity): inference on
    # its test set, e.g. with models trained on gravity-frame hoi_gen data, and training (fine-tuning) on it
    python preprocess/hoigen/run_bimart.py infer_arctic --config_file preprocess/hoigen/configs/bimart_inference_hoigen_on_arctic_gravity.yaml
    python preprocess/hoigen/run_bimart.py train_motion_arctic  --yaml_file <config with data.base_dir: data/arctic_processed_data_gravity>
    python preprocess/hoigen/run_bimart.py train_contact_arctic --yaml_file <config with base_dir: data/arctic_processed_data_gravity>

    # hoi_gen's object split (object_split.py, config key hoigen_split): inference on its test objects' chosen windows,
    # with a model trained on its training objects or with one trained on ARCTIC (configs/object_split/)
    python preprocess/hoigen/run_bimart.py infer_hoigen --config_file preprocess/hoigen/configs/object_split/bimart_inference_hoigen_split.yaml

    # hoi_gen + ARCTIC's training sequences together (gravity frame, natural mix; data.py's Mixed* datasets)
    python preprocess/hoigen/run_bimart.py train_motion_mixed  --yaml_file preprocess/hoigen/configs/train_motion_mixed.yaml
    python preprocess/hoigen/run_bimart.py train_contact_mixed --yaml_file preprocess/hoigen/configs/train_contact_mixed.yaml

Everything after the first argument goes to the script. The hoi_gen modes swap data.py's hoi_gen datasets into
BimArt's dataset modules (data.install()); the *_arctic modes swap in the ARCTIC datasets that read the re-framed
mesh dict from the config's base dir (data.install_arctic()); the *_mixed modes swap in the mixed datasets, reading
arctic_base_dir from the --yaml_file config (data.install_mixed()). Then the script runs as __main__.
Without an object split every hoi_gen sequence is training data, so evaluation runs on ARCTIC. ARCTIC in BimArt's original
frame needs none of this: run BimArt's scripts directly (e.g. configs/bimart_inference_hoigen_on_arctic.yaml).

Held-out object folds (folds.py, configs/folds/): every mode reads its config (--yaml_file or --config_file) and
applies the config's `fold` / `fold_exclude_near` (data.set_fold), e.g.
    python preprocess/hoigen/run_bimart.py train_contact_arctic --yaml_file preprocess/hoigen/configs/folds/train_contact_foldC_arctic.yaml
    python preprocess/hoigen/run_bimart.py train_contact_mixed  --yaml_file preprocess/hoigen/configs/folds/train_contact_foldC_mixed.yaml
    python preprocess/hoigen/run_bimart.py infer_arctic --config_file preprocess/hoigen/configs/folds/bimart_inference_foldC_mixed.yaml
'''
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TRAIN_MOTION, TRAIN_CONTACT = "train_motion/train_motion_model.py", "contact_prior/train_contact_model.py"
MODES = {"train_motion": (TRAIN_MOTION, "hoigen"), "train_contact": (TRAIN_CONTACT, "hoigen"),
         "infer_arctic": ("inference/bimart_inference.py", "arctic"),
         "infer_hoigen": ("inference/bimart_inference.py", "hoigen"),
         "train_motion_arctic": (TRAIN_MOTION, "arctic"), "train_contact_arctic": (TRAIN_CONTACT, "arctic"),
         "train_motion_mixed": (TRAIN_MOTION, "mixed"), "train_contact_mixed": (TRAIN_CONTACT, "mixed")}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODES:
        sys.exit(__doc__)
    if os.path.abspath(os.getcwd()) != ROOT:
        sys.exit("run from the BimArt root (%s): BimArt's scripts open assets/ and config_files/ relative to it" % ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from preprocess.hoigen import data
    from utils import yaml_util
    script, datasets = MODES[sys.argv[1]]
    args = sys.argv[2:]
    cfg_flag = next((f for f in ("--yaml_file", "--config_file") if f in args), None)
    cfg = yaml_util.load_yaml(args[args.index(cfg_flag) + 1]) if cfg_flag else {}
    data.set_fold(cfg)
    if sys.argv[1] == "infer_hoigen" and not data.FOLD["hoigen_split"]:
        sys.exit("infer_hoigen tests the hoi_gen object split: the config needs a hoigen_split key")
    if datasets == "hoigen":
        data.install()
    elif datasets == "arctic":
        data.install_arctic()
    else:
        if cfg_flag != "--yaml_file":
            sys.exit("the *_mixed modes need --yaml_file (a config with arctic_base_dir)")
        data.install_mixed(cfg)
    from preprocess.hoigen import infer_parallel
    if sys.argv[1].startswith("infer_") and os.environ.get(infer_parallel.SHARD_ENV):
        infer_parallel.install_shard(args[args.index("--config_file") + 1])  # a worker of infer_parallel.py
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
