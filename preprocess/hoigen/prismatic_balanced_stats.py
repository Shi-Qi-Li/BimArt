"""Pool training moments for ARCTIC and either prismatic or hinge windows.

For each raw moment the 50/50 target is w M + (1-w) H, where M is the
window-weighted mixture, H is HOI-Gen alone and w = 0.5 / P(ARCTIC in M).
With --source hinge, w > 1 removes the excess HOI-Gen contribution.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def pool(mixed, hoigen, w):
    a, b = [s["mean"].astype(np.float64) for s in (mixed, hoigen)]
    x, y = [s["std"].astype(np.float64) for s in (mixed, hoigen)]
    mean = w*a + (1-w)*b
    variance = w*x**2 + (1-w)*y**2 + w*(1-w)*(a-b)**2
    if np.any(variance < 0):
        raise ValueError("Inconsistent mixed and HOI-Gen training statistics")
    return mean, np.sqrt(variance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("prismatic", "hinge"), default="prismatic")
    source = parser.parse_args().source
    if source == "hinge":
        root = Path("data/hoigen_arctic_mixed_original")
        dirs = [root, Path("data/hoigen_processed_data_arctic_original")]
        arctic = "arctic_processed_data"
    else:
        root = Path("data/prismatic_split")
        dirs = [root/"mixed", root/"hoigen"]
        arctic = "arctic_processed_data_gravity"
    old, single = [json.loads((d/"norm_stats_info.json").read_text()) for d in dirs]
    counts = old["train_windows_by_source"]
    assert counts == {"arctic": 119905, "hoigen": 292548 if source == "hinge" else 31450}
    assert single["train_windows_by_source"] == {"hoigen": counts["hoigen"]}
    assert old.get("hoigen_split") == single.get("hoigen_split")
    # The original mixed run was saved under a different BimArt checkout.
    assert Path(old["sources"]["hoigen"]).name == Path(single["sources"]["hoigen"]).name
    assert Path(old["sources"]["arctic"]).name == arctic
    if source == "hinge":
        assert Path(single["sources"]["hoigen"]).name == dirs[1].name
        old["sources"] = {"arctic": str(Path("data", arctic).resolve()), "hoigen": str(dirs[1].resolve())}
    assert all(info["shared_translation_std"] and info["frames"] == 64*info["train_windows"]
               for info in [old, single])
    w = .5 * sum(counts.values()) / counts["arctic"]
    info = dict(old, source_weights={"arctic": .5, "hoigen": .5},
                recipe=f"50/50 training windows via pooled mixed and {source} population moments",
                input_weights={"mixed": w, "hoigen": 1-w})
    output = root/"balanced"
    output.mkdir(exist_ok=True)
    for name, gkey in [("motion", "global_states"), ("contact", "curr_global_states")]:
        file = name+"_norm_stats.pkl"
        mixed, hoigen = [pickle.loads((d/file).read_bytes()) for d in dirs]
        assert mixed.keys() == hoigen.keys()
        stats = {}
        for key in mixed:
            items = [dict(mixed[key]), dict(hoigen[key])]
            # Restore axis-specific translation spreads before pooling and re-sharing.
            if key in (gkey, "prev_global_states"):
                tag = name+" "+gkey
                for it, src in zip(items, [old, single]):
                    it["std"] = it["std"].astype(np.float64)
                    it["std"][..., 3:6] = src[tag]["translation_std_per_axis_m"]
            mean, std = pool(*items, w)
            if key in (gkey, "prev_global_states"):
                axes = std[..., 3:6].reshape(-1)
                shared = float(np.sqrt(np.mean(axes**2)))
                info[tag] = {"translation_std_per_axis_m": axes.tolist(), "translation_std_shared_m": shared}
                std[..., 3:6] = shared
            assert np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std >= 0)
            stats[key] = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
        (output/file).write_bytes(pickle.dumps(stats))
        print(output/file, info[name+" "+gkey])
    (output/"norm_stats_info.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    main()
