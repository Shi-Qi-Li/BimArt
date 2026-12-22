"""Render one silent MP4 per trusted BimArt prediction, without a display."""

import argparse
import json
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import polyscope as ps
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_motion import HANDS, MANO_DIR, load_mano_faces, load_motion, vertices


def camera_space(data, azimuth, elevation, axes):
    """Use one target, orientation and orthographic scale for the entire clip."""
    obj = vertices(data["obj_verts"])
    hands = [vertices(data["pred"][side]["verts"]) for side in HANDS]
    if any(hand.shape != (len(obj), 778, 3) for hand in hands):
        raise ValueError("Expected two MANO hands with one mesh per object frame")

    if axes == "object":
        # Undo only the initial base rotation. Later rotation stays visible.
        state = np.asarray(data["obj_gt_states"]).reshape(-1, 7)[0]
        rotation = Rotation.from_rotvec(state[1:4]).as_matrix()
        obj = obj @ rotation
        hands = [hand @ rotation for hand in hands]
    center = (obj[0].min(0) + obj[0].max(0)) / 2

    # Same Z-up orbit as scripts/motion_viewer.html. Positive Z faces the camera.
    yaw, pitch = np.deg2rad([azimuth, elevation])
    right = [-np.sin(yaw), np.cos(yaw), 0]
    eye = [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)]
    basis = np.column_stack((right, np.cross(eye, right), eye))
    meshes = [(mesh - center) @ basis for mesh in (obj, *hands)]
    extent = max(np.abs(mesh[..., :2]).max() for mesh in meshes)
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Invalid projected mesh extent")
    # Fit all frames with a 5% margin on either side of the limiting dimension.
    return [mesh * (0.90 / extent) for mesh in meshes]


def init_renderer(size, egl_device):
    ps.set_use_prefs_file(False)
    ps.set_verbosity(0)
    if egl_device is not None:
        ps.set_egl_device_index(egl_device)
    ps.init("openGL3_egl")
    ps.set_window_size(size, size)
    ps.set_SSAA_factor(2)
    ps.set_ground_plane_mode("none")
    ps.set_background_color((0.005, 0.011, 0.020))
    ps.set_automatically_compute_scene_extents(False)
    ps.set_bounding_box((-1, -1, -1), (1, 1, 1))
    ps.set_length_scale(2)
    ps.set_view_projection_mode("orthographic")
    # Polyscope's orthographic half-height is 2 * length_scale * tan(fov / 2).
    ps.set_vertical_fov_degrees(np.degrees(2 * np.arctan(0.25)))


def render_frames(data, mano_faces, args):
    obj, left, right = camera_space(data, args.azimuth, args.elevation, args.axes)
    faces = np.asarray(data["obj_faces"])
    parts = np.asarray(data["obj_parts"]).reshape(-1)
    if (parts.size != obj.shape[1] or faces.ndim != 2 or faces.shape[1] != 3
            or not faces.size or faces.min() < 0 or faces.max() >= parts.size):
        raise ValueError("Invalid object mesh topology")
    ps.remove_all_structures()
    mesh = ps.register_surface_mesh("object", obj[0], faces, material="clay",
                                    smooth_shade=False, back_face_policy="identical")
    moving = parts[faces[:, 0]] == 0
    colors = np.where(moving[:, None], [0.42, 0.79, 0.81], [0.21, 0.36, 0.52])
    mesh.add_color_quantity("parts", colors, defined_on="faces", enabled=True)
    surfaces = [mesh]
    for side, hand, triangles, color in zip(HANDS, (left, right), mano_faces,
                                            [(1., 0.58, 0.20), (1., 0.34, 0.56)]):
        surfaces.append(ps.register_surface_mesh(side, hand[0], triangles, color=color,
                                                 material="clay", smooth_shade=True,
                                                 back_face_policy="identical"))
    distance = max(4, 1 + max(mesh[..., 2].max() for mesh in (obj, left, right)))
    ps.look_at_dir((0, 0, distance), (0, 0, 0), (0, 1, 0))
    for frame in zip(obj, left, right):
        for surface, positions in zip(surfaces, frame):
            surface.update_vertex_positions(positions)
        pixels = ps.screenshot_to_buffer(transparent_bg=False, include_UI=False)
        if pixels.shape != (args.size, args.size, 4):
            raise RuntimeError(f"Unexpected EGL framebuffer shape {pixels.shape}")
        yield pixels


def encoder_options():
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if " libx264 " in encoders:
        return ["-c:v", "libx264", "-crf", "16", "-preset", "fast"]
    if " libopenh264 " in encoders:
        return ["-c:v", "libopenh264", "-b:v", "6M"]
    raise RuntimeError("FFmpeg needs an H.264 encoder (libx264 or libopenh264)")


def write_video(path, frames, args, encoder):
    # Publish only complete videos, so an interrupted export can be resumed.
    with NamedTemporaryFile(suffix=".mp4", dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        camera = f"BimArt axes={args.axes} azimuth={args.azimuth:g} elevation={args.elevation:g}"
        command = [
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
            "-s", f"{args.size}x{args.size}", "-framerate", str(args.fps), "-i", "-",
            "-an", *encoder, "-pix_fmt", "yuv420p", "-metadata", f"comment={camera}",
            "-movflags", "+faststart", str(temporary),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for frame in frames:
                process.stdin.write(frame.tobytes())
        if process.returncode:
            raise RuntimeError(f"FFmpeg exited with status {process.returncode}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def inputs(source, windows):
    if source.is_file():
        if windows or not source.name.endswith("_kp.npy"):
            raise ValueError("For a single file, provide a *_kp.npy path without --window")
        return [source]
    paths = sorted(source.glob("*_kp.npy"))
    if not paths:
        raise ValueError(f"No *_kp.npy files found in {source}")
    if windows:
        available = {path.name.rsplit("_batch", 1)[0] for path in paths}
        missing = set(windows) - available
        if missing:
            raise ValueError(f"Missing windows: {', '.join(sorted(missing))}")
        paths = [p for p in paths if p.name.rsplit("_batch", 1)[0] in windows]
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="One *_kp.npy or a directory of saved predictions")
    parser.add_argument("--out", required=True, type=Path, help="Directory for MP4 files")
    parser.add_argument("--manifest", type=Path, help="Write a JSON list of the selected MP4 paths, including reused clips")
    parser.add_argument("--window", nargs="+", help="Only render these window IDs (all runs)")
    parser.add_argument("--azimuth", type=float, default=0, help="Degrees from +X toward +Y (default 0)")
    parser.add_argument("--elevation", type=float, default=45, help="Degrees above XY (default 45)")
    parser.add_argument("--axes", choices=["world", "object"], default="world",
                        help="Orient the camera using world axes (default) or frame-zero object axes")
    parser.add_argument("--size", type=int, default=512, help="Square video width in pixels (default %(default)s)")
    parser.add_argument("--fps", type=float, default=30, help="Source frame rate (default 30)")
    parser.add_argument("--mano", type=Path, default=MANO_DIR, help="MANO pickle directory")
    parser.add_argument("--egl-device", type=int, help="EGL device index for headless Polyscope")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing MP4 files")
    args = parser.parse_args()
    if args.size < 2 or args.size % 2 or not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--size must be positive and even, and --fps must be positive")
    if not np.isfinite(args.azimuth) or not -90 <= args.elevation <= 90:
        parser.error("Expected finite --azimuth and --elevation between -90 and 90")

    try:
        sources = inputs(args.input, args.window)
        args.out.mkdir(parents=True, exist_ok=True)
        jobs = [(p, args.out / (p.name.removesuffix("_kp.npy") + ".mp4")) for p in sources]
        pending = [(p, out) for p, out in jobs if args.overwrite or not out.exists()]
        print(f"Rendering {len(pending)} videos, skipping {len(jobs) - len(pending)} existing files", flush=True)
        if pending:
            encoder = encoder_options()
            mano_faces = load_mano_faces(args.mano)
            init_renderer(args.size, args.egl_device)
            for i, (source, out) in enumerate(pending, 1):
                print(f"[{i}/{len(pending)}] {out}", flush=True)
                frames = render_frames(load_motion(source), mano_faces, args)
                write_video(out, frames, args, encoder)
        if args.manifest:
            args.manifest.write_text(json.dumps([str(out.resolve()) for _, out in jobs]) + "\n")
    except (OSError, ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
