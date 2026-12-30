"""Export synchronized 3D comparisons from trusted BimArt inference outputs."""

import argparse
import base64
from collections import defaultdict
import gzip
from io import BytesIO
import json
from pathlib import Path
import pickle
import re
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.lib import format as npy_format


HERE = Path(__file__).resolve().parent
OUTPUT_NAME = re.compile(r"([\w-]+_[a-z0-9]+_\d+)_batch\d+_run(\d+)_kp\.npy", re.ASCII)
HANDS = ("left", "right")
MANO_DIR = HERE.parent / "assets/mano_v1_2/mano"


def load_mano_faces(directory):
    faces = []
    for side in HANDS:
        with (directory / f"MANO_{side.upper()}.pkl").open("rb") as stream:
            faces.append(pickle.load(stream, encoding="latin1")["f"])
    return faces


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Older outputs pickle CUDA MANO parameters alongside the NumPy vertices.
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            import torch

            return lambda data: torch.load(BytesIO(data), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def load_motion(path):
    with path.open("rb") as stream:
        version = npy_format.read_magic(stream)
        readers = {(1, 0): npy_format.read_array_header_1_0, (2, 0): npy_format.read_array_header_2_0}
        if version not in readers:
            raise ValueError(f"Unsupported NPY version {version} in {path}")
        shape, _, dtype = readers[version](stream)
        if shape or not dtype.hasobject:
            raise ValueError(f"Expected a saved BimArt output dictionary in {path}")
        return CPUUnpickler(stream).load().item()


def discover(directory):
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted(directory.glob("*_kp.npy")):
        match = OUTPUT_NAME.fullmatch(path.name)
        if match:
            window, run = match.groups()
            groups[window][int(run)].append(path)
    if not groups:
        raise ValueError(f"No BimArt outputs found in {directory}")
    return groups


def vertices(value):
    array = np.asarray(value)
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3 or array.shape[2] != 3 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"Expected finite vertices with shape (frames, vertices, 3), got {array.shape}")
    return array


def hand_vertices(data, key):
    left, right = (vertices(data[key][side]["verts"]) for side in HANDS)
    if left.shape != right.shape or left.shape[1] != 778:
        raise ValueError(f"Expected two aligned MANO meshes in {key}")
    return np.concatenate([left, right], axis=1)


def encode(array, *, compress=True):
    raw = array.tobytes()
    if compress:
        raw = gzip.compress(raw, compresslevel=3, mtime=0)
    return base64.b64encode(raw).decode("ascii")


def write_html(path, html):
    write_chunks(path, [html])


def write_chunks(path, chunks):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.writelines(chunks)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def viewer_template(name):
    template = (HERE / name).read_text(encoding="utf-8")
    renderer = (HERE / "motion_renderer.js").read_text(encoding="utf-8")
    return template.replace("__MOTION_RENDERER__", renderer)


def script_json(value):
    return json.dumps(value, separators=(",", ":")).replace("<", "\\u003c")


def gallery_chunks(payloads):
    """Stream separate data blocks so the browser can decode just the visible windows."""
    start, end = viewer_template("motion_gallery.html").split("__MOTION_WINDOWS__")
    yield start
    for i, data in enumerate(payloads):
        info = {k: data[k] for k in ("window", "frames", "frameCount", "fps", "view")}
        info["models"] = {label: list(map(str, runs)) for label, runs in data["models"].items()}
        yield f'<script type="application/json" id="motion-{i}">'
        yield script_json(data)
        yield f'</script>\n<script>addWindow({i},{script_json(info)})</script>\n'
    yield end


def export_window(window, model_runs, mano_faces, stride, fps, *, gallery=False):
    first_model = next(iter(model_runs.values()))
    first_path = first_model[min(first_model)][0]
    first = load_motion(first_path)
    obj = vertices(first["obj_verts"])
    gt = hand_vertices(first, "gt")
    faces, parts = np.asarray(first["obj_faces"]), np.asarray(first["obj_parts"])
    if gt.shape[0] != obj.shape[0]:
        raise ValueError(f"Ground-truth hands and object have different frame counts in {first_path.name}")

    frame_count, object_count, _ = obj.shape
    frames = sorted(set(range(0, frame_count, stride)) | {frame_count - 1})
    lower, upper = obj.min(axis=(0, 1)), obj.max(axis=(0, 1))
    center = (lower + upper) / 2
    extent = 0.0
    # Frame every run at the same scale, including hands far from the object.
    # Project onto the initial camera axes used by the WebGL viewer.
    yaw, pitch = -0.9, 0.46
    sy, cy, sp, cp = np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch)
    camera = np.array([[-sy, -sp * cy, cp * cy], [cy, -sp * sy, cp * sy], [0, cp, sp]])
    bounds = []

    def pack(verts):
        nonlocal extent
        centered = verts[frames] - center
        extent = max(extent, float(np.linalg.norm(centered, axis=2).max()))
        if gallery:
            projected = centered.reshape(-1, 3) @ camera
            bounds.append((projected.min(axis=0), projected.max(axis=0)))
        # Quantize to 0.1 mm or coarser if needed to fit the signed 16-bit range.
        step = max(0.0001, float(np.abs(centered).max()) / 32767)
        quantized = np.rint(centered / step).astype("<i2")
        delta = np.diff(quantized, axis=0, prepend=np.zeros_like(quantized[:1]))
        return {"step": step, "data": encode(delta)}

    topology = [faces[parts[faces[:, 0]] != 0], faces[parts[faces[:, 0]] == 0], *mano_faces]
    payload = {
        "window": window,
        "frames": frames,
        "frameCount": frame_count,
        "fps": fps,
        "objectCount": object_count,
        "faces": [encode(np.asarray(f, dtype="<u4"), compress=False) for f in topology],
        "object": pack(obj),
        "gt": pack(gt),
        "models": {},
    }
    for label, runs in model_runs.items():
        samples = {}
        for run, paths in sorted(runs.items()):
            if len(paths) != 1:
                raise ValueError(f"Multiple files for {window}, run {run} in {paths[0].parent}")
            path = paths[0]
            data = first if path == first_path else load_motion(path)
            current_obj = vertices(data["obj_verts"])
            current_gt = hand_vertices(data, "gt")
            if (current_obj.shape != obj.shape or current_gt.shape != gt.shape
                    or not np.array_equal(data["obj_faces"], faces)
                    or not np.array_equal(data["obj_parts"], parts)
                    or not np.allclose(current_obj, obj, rtol=0, atol=1e-5)
                    or not np.allclose(current_gt, gt, rtol=0, atol=1e-5)):
                raise ValueError(f"Ground truth differs in {path}. Check the test split, window length, and coordinate frame.")
            pred = hand_vertices(data, "pred")
            if pred.shape != gt.shape:
                raise ValueError(f"Predicted hands and ground truth have different frame counts in {path}")
            samples[run] = pack(pred)
        payload["models"][label] = samples
    payload["extent"] = max(extent, 0.01)
    if gallery:
        lows, highs = zip(*bounds)
        lo, hi = np.min(lows, axis=0) / payload["extent"], np.max(highs, axis=0) / payload["extent"]
        payload["view"] = {"yaw": yaw, "pitch": pitch, "center": (camera @ ((lo + hi) / 2)).tolist(),
                           "size": (hi - lo)[:2].tolist()}
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arctic", required=True, type=Path, help="ARCTIC-only directory containing *_kp.npy")
    parser.add_argument("--mixed", required=True, type=Path, help="Mixed directory containing *_kp.npy")
    third_model = parser.add_mutually_exclusive_group()
    third_model.add_argument("--mixed-no-coffee", type=Path, help="Optional mixed-no-coffee directory containing *_kp.npy")
    third_model.add_argument("--prismatic", type=Path, help="Prismatic-only directory for a prismatic comparison")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for HTML files")
    parser.add_argument("--single-page", action="store_true", help="Show all windows inline in one offline index.html")
    parser.add_argument("--mixed-label", help="Display name for the mixed model")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--window", nargs="+", help="One or more window IDs, such as microwave_use_04_s09_356")
    selection.add_argument("--all", action="store_true", help="Export every window present in all input directories")
    parser.add_argument("--stride", type=int, default=2, help="Keep every Nth frame and the last frame (default 2)")
    parser.add_argument("--fps", type=float, default=30, help="Source frame rate (default 30)")
    parser.add_argument("--mano", type=Path, default=MANO_DIR, help="MANO pickle directory")
    args = parser.parse_args()
    if args.stride < 1 or not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--stride and --fps must be positive")

    try:
        mixed_label = args.mixed_label or ("Prismatic + ARCTIC" if args.prismatic else "Mixed")
        if mixed_label in {"ARCTIC only", "Prismatic only", "Mixed no coffee"}:
            raise ValueError("The mixed label must be distinct from the other model labels")
        directories = {"ARCTIC only": args.arctic, mixed_label: args.mixed}
        if args.prismatic is not None:
            directories["Prismatic only"] = args.prismatic
            if not args.single_page:
                # Preserve the existing individual viewer's panel order.
                directories = dict(reversed(list(directories.items())))
        elif args.mixed_no_coffee is not None:
            directories["Mixed no coffee"] = args.mixed_no_coffee
        models = {label: discover(directory) for label, directory in directories.items()}
        common = set.intersection(*(set(model) for model in models.values()))
        windows = sorted(common) if args.all else list(dict.fromkeys(args.window))
        if not windows:
            raise ValueError("No common windows found")
        missing = [window for window in windows if window not in common]
        if missing:
            raise ValueError(f"Missing in at least one input directory: {', '.join(missing)}")

        mano_faces = load_mano_faces(args.mano)
        args.out.mkdir(parents=True, exist_ok=True)

        def payload_for(window):
            model_runs = {label: model[window] for label, model in models.items()}
            return export_window(window, model_runs, mano_faces, args.stride, args.fps, gallery=args.single_page)

        if args.single_page:
            path = args.out / "index.html"
            write_chunks(path, gallery_chunks(map(payload_for, windows)))
            print(f"{path} ({len(windows)} windows, {path.stat().st_size / 2**20:.1f} MiB)")
            return

        template = viewer_template("motion_viewer.html")
        for window in windows:
            path = args.out / f"{window}.html"
            write_html(path, template.replace("__MOTION_DATA__", script_json(payload_for(window))))
            print(f"{path} ({path.stat().st_size / 2**20:.1f} MiB)", flush=True)
        links = "\n".join(f'<li><a href="{window}.html">{window}</a></li>' for window in windows)
        write_html(args.out / "index.html", f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BimArt motion comparisons</title>
<style>body {{ font: 1rem/1.6 system-ui; margin: 2rem auto; padding: 0 1rem; max-width: 44rem; color-scheme: light dark; }}</style>
<h1>BimArt motion comparisons</h1><ul>{links}</ul></html>
""")
    except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
