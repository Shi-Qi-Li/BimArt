'''
Train BimArt's models on the converted hoi_gen data with BimArt's own, unmodified scripts. From the BimArt root, in
`bimart_env`:

    python preprocess/hoigen/run_bimart.py train_motion  --yaml_file preprocess/hoigen/configs/train_motion_hoigen.yaml
    python preprocess/hoigen/run_bimart.py train_contact --yaml_file preprocess/hoigen/configs/train_contact_hoigen.yaml

Everything after the first argument goes to the script. It swaps preprocess/hoigen/data.py's datasets into BimArt's
dataset modules (data.install()), then runs the script as __main__. Every hoi_gen sequence is training data (no test
split), so evaluation runs on other data, e.g. BimArt's own inference/bimart_inference.py on ARCTIC's test set
(run directly, not through this file).
'''
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SCRIPTS = {"train_motion": "train_motion/train_motion_model.py",
           "train_contact": "contact_prior/train_contact_model.py"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in SCRIPTS:
        sys.exit(__doc__)
    if os.path.abspath(os.getcwd()) != ROOT:
        sys.exit("run from the BimArt root (%s): BimArt's scripts open assets/ and config_files/ relative to it" % ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from preprocess.hoigen import data
    data.install()
    script = SCRIPTS[sys.argv[1]]
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
