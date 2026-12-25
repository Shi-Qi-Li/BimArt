"""Make the gravity-frame hinge and prismatic training sets one HOI-Gen dataset.

From the repository root in bimart_env, after both feature exports:

    python -m preprocess.hoigen.combine_joint_splits
    python preprocess/hoigen/stats.py --base_dir data/hoigen_hinge_prismatic \
        --hoigen_split data/hoigen_hinge_prismatic/split.json \
        --arctic_dir data/arctic_processed_data_gravity --out_dir data/arctic_hinge_prismatic

Only the mesh dictionary and split metadata are materialized. The object directories
link to the original features, so keep both source directories in place.
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocess.hoigen import hoigen_utils as hu


OUTPUT = Path("data/hoigen_hinge_prismatic")
SOURCES = (
    (Path("data/hoigen_processed_data"), Path("preprocess/hoigen/splits/objects.json")),
    (Path("data/hoigen_processed_prismatic"), Path("preprocess/hoigen/splits/prismatic_objects.json")),
)


def build(directory):
    combined = {"train": [], "test": [], "test_objects": {}, "sources": []}
    meshes = {}
    for source, manifest in SOURCES:
        split = hu.load_object_split(manifest)
        available = hu.load_split(source)
        clips = split["train"] + split["test"]
        if set(clips) != set(available["train"] + available["test"]) or len(set(clips)) != len(clips):
            raise ValueError(f"Feature coverage or duplicate clip in {manifest}")
        if set(split["test_objects"]) != set(split["test"]):
            raise ValueError(f"Missing test window metadata in {manifest}")
        train, test = ({rel.split('/')[0] for rel in split[k]} for k in ("train", "test"))
        if train & test or (train | test) & meshes.keys():
            raise ValueError(f"Overlapping object keys in {manifest}")
        mesh = np.load(source / hu.MESH_DICT_NAME, allow_pickle=True).item()
        for key in sorted(train | test):
            meshes[key] = mesh[key]
            # Relative to the final dataset location after the staging directory is renamed.
            (directory / key).symlink_to(os.path.relpath(source / key, OUTPUT), target_is_directory=True)
        for rel in clips:
            for path in hu.processed_paths(source, rel):
                if not Path(path).stat().st_size:
                    raise ValueError(f"Empty feature file {path}")
        for part in ("train", "test"):
            combined[part].extend(split[part])
        combined["test_objects"].update(split["test_objects"])
        combined["sources"].append({"base_dir": str(source), "hoigen_split": str(manifest)})
        print(f"{source} training objects {len(train)}, held out {len(test)}")
    np.save(directory / hu.MESH_DICT_NAME, meshes)
    (directory / hu.SPLIT_NAME).write_text(json.dumps(combined, indent=1) + "\n")


if __name__ == "__main__":
    if OUTPUT.exists():
        raise SystemExit(f"{OUTPUT} already exists")
    with TemporaryDirectory(dir=OUTPUT.parent) as temp:
        directory = Path(temp) / "features"
        directory.mkdir()
        build(directory)
        directory.rename(OUTPUT)
