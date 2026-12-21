'''
Shared helpers for the hoi_gen -> BimArt conversion: names, the hold-span crop and the window rule.
numpy only, so both conda envs (`art` for export.py, `bimart_env` for the rest) can import it.
'''
import json
import os
import re

import numpy as np

ATTACHED = 2            # hoi_gen hand_state code: 0 free, 1 approaching, 2 attached, 3 releasing
MARGIN = 10             # frames kept before the first hold and after the last hold (0.33 s at 30 fps)
MAX_NO_HAND_FRAC = 0.5  # a window is dropped when more than this fraction of its frames has no hand attached
PRED_HORIZON = 64       # BimArt's window length (config data.pred_horizon)
MESH_DICT_NAME = "mesh_dict_unit_sphere_085_no_recenter.npy"
SPLIT_NAME = "split.json"
VERTICAL_COS = float(np.cos(np.radians(45)))  # a hinge within 45 deg of world up counts as vertical
OPEN_WIDEN = float(np.radians(20))  # opening_sign compares the clip's extreme angles, widened by this
OPEN_TOL = 0.02         # relative closeness difference under which a part has no closed side (wheels, screw caps)
SHAPE_POINTS = 2000     # surface samples per part for opening_sign and match_turn
SLIDE_MIN_TRAVEL = 0.02         # m: sliders that travel less over the clip are presses (buttons, pumps, clicks)
SLIDE_MIN_WINDOW_TRAVEL = 0.01  # m: a slider clip needs a test window in which the slider moves at least this far
SLIDE_WIDEN = 0.01      # m: slide_opening_sign compares the clip's extreme positions, widened by this
SLIDE_REF_STEPS = 41    # positions export.py's slider_frame compares between the closed limit and the clip


def axis_rotation(axis, angle):
    '''Rotation matrix about the unit `axis` (Rodrigues).'''
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def closeness(moving, fixed, size):
    '''How closely two point sets lie together: the mean of 1 / (distance + 1% of size) over all pairs, times size.
    Highest with the part folded onto or shut against the other, whatever the hinge is (lid, door, cap, blade).'''
    d2 = (moving ** 2).sum(1)[:, None] + (fixed ** 2).sum(1)[None] - 2 * moving @ fixed.T
    return float((size / (np.sqrt(np.maximum(d2, 0)) + 0.01 * size)).mean())


def opening_sign(moving, fixed, axis, lo, hi):
    '''Which way a hinged part opens, from its shape alone -> (sign, margin). moving / fixed: surface points relative
    to a point on the hinge, with the moving part at joint angle 0; lo < hi: the two joint angles to compare. sign +1:
    a growing angle takes the part away from the fixed part (lo is the closed side), -1: hi is the closed side, 0: no
    closed side (the two ends are equally close within OPEN_TOL). It does not look at where a clip starts: clips that
    start open (every ARCTIC phone and ketchup sequence, most hoi_gen laptops) would come out reversed.'''
    size = float(np.sqrt(max((moving ** 2).sum(1).max(), (fixed ** 2).sum(1).max())))
    c_lo, c_hi = (closeness(moving @ axis_rotation(axis, a).T, fixed, size) for a in (lo, hi))
    margin = (c_lo - c_hi) / max(c_lo, c_hi)
    return (0.0 if abs(margin) < OPEN_TOL else float(np.sign(margin))), margin


def slide_opening_sign(moving, fixed, axis, lo, hi):
    '''opening_sign for a slider: which way it opens, from its shape alone -> (sign, margin). moving / fixed: surface
    points, the moving part at joint position 0; lo < hi: the two positions to compare (m along the unit `axis`).
    sign +1: a growing position takes the part away from the fixed part (lo is the closed side: a drawer in, a lid
    seated, a plunger pushed home, jaws together), -1: hi is the closed side, 0: no closed side within OPEN_TOL (a
    zipper's slider on its tape).'''
    c_lo, c_hi = slide_closeness(moving, fixed, axis, (lo, hi))
    margin = (c_lo - c_hi) / max(c_lo, c_hi)
    return (0.0 if abs(margin) < OPEN_TOL else float(np.sign(margin))), margin


def slide_closeness(moving, fixed, axis, positions):
    '''closeness of the moving part to the fixed part with the moving part moved to each of `positions` (m along the
    unit `axis`, relative to where `moving` is given) -> [len(positions)].'''
    size = float(np.sqrt(max((moving ** 2).sum(1).max(), (fixed ** 2).sum(1).max())))
    return np.array([closeness(moving + d * np.asarray(axis), fixed, size) for d in positions])


def test_window_travel(q, hand_state, pred_horizon=PRED_HORIZON):
    '''[[start, range of q in the window]] over BimArt's test windows of a saved (cropped) clip: q and hand_state
    of the saved frames.'''
    q = np.asarray(q, np.float64)
    return [[int(s), float(np.ptp(q[s:s + pred_horizon]))] for s in split_windows(hand_state, "test", pred_horizon)]


def slide_verts_to_world_batch(verts, parts, state):
    '''BimArt's utils/data_util.object_verts_to_world_batch for a slider template (export.py --joint_type prismatic):
    the top part (parts == 0) moves by state[0] along z instead of turning, then the whole object takes the rotation
    state[1:4] (axis-angle) and the translation state[4:7], as in BimArt. verts [N, 3] and state [T, 7] in the same
    length unit -> [T, N, 3].'''
    from scipy.spatial.transform import Rotation as R
    state = np.asarray(state, np.float64)
    verts = np.asarray(verts, np.float64)
    v = np.broadcast_to(verts, (len(state),) + verts.shape).copy()
    v[:, np.asarray(parts) == 0, 2] += state[:, None, 0]
    return np.einsum("tij,tnj->tni", R.from_rotvec(state[:, 1:4]).as_matrix(), v) + state[:, None, 4:7]


def slide_radius(verts, parts, lo, hi):
    '''The farthest any vertex of a slider template gets from the origin with its top part anywhere in [lo, hi] along z
    (|p + d z| is convex in d, so the ends decide).'''
    verts = np.asarray(verts, np.float64)
    top = np.asarray(parts) == 0
    r = 0.0
    for d in (lo, hi):
        v = verts.copy()
        v[top, 2] += d
        r = max(r, float(np.linalg.norm(v, axis=1).max()))
    return r


def gravity_axes(z, up, toward):
    '''Template axes of the "gravity" rule, given the template z axis (the hinge, already signed) and, in the same
    coordinates, world up and the object -> person direction with the object at rest. export.py (hoi_gen) and
    arctic_frame.py (ARCTIC) both call this, so the two datasets get exactly the same rule:
      * horizontal hinge (|cos(z, up)| < VERTICAL_COS): y = world up, projected perpendicular to z;
      * vertical hinge: z is (about) up already, so x = toward the person, projected perpendicular to z.
    Returns (x, y, z, hinge): orthonormal, right-handed axes and "vertical" / "horizontal".'''
    z = np.asarray(z, np.float64) / np.linalg.norm(z)
    up, toward = np.asarray(up, np.float64), np.asarray(toward, np.float64)
    if abs(float(z @ up)) >= VERTICAL_COS:
        x = toward - (toward @ z) * z
        x /= np.linalg.norm(x)
        return x, np.cross(z, x), z, "vertical"
    y = up - (up @ z) * z
    y /= np.linalg.norm(y)
    return np.cross(y, z), y, z, "horizontal"


# hoi_gen objects whose moving part is the one that moves on an ARCTIC object: object key, then clip name or joint
# (both must match), and what must not appear. A mixer's speed knob or a microwave's turntable is no counterpart.
ARCTIC_COUNTERPARTS = [
    ("laptop", r"laptop", r"", r"key_|button|touchpad|trackpad|fan(_|\b)"),
    ("microwave", r"microwave", r"door", r"turntable|knob|dial"),
    ("box", r"(^|-)box(-|$)", r"lid|cover|top", r"latch|hasp|handle|drawer|crank|knob|adjuster"),
    ("scissors", r"scissor", r"", r""),
    ("phone", r"flip-phone|foldable", r"", r"wheel|button|key_"),
    ("ketchup", r"bottle", r"flip_cap|flip_lid", r"jack"),
    ("mixer", r"mixer", r"head", r"knob|lever|switch|dial"),
]


def arctic_counterpart(key, motion, joint_name):
    '''The ARCTIC object a hoi_gen clip corresponds to (same object type and same moving part), or None.'''
    part = (motion + " " + joint_name).lower()
    for cat, key_re, part_re, not_re in ARCTIC_COUNTERPARTS:
        if re.search(key_re, key.lower()) and re.search(part_re, part) and not (not_re and re.search(not_re, part)):
            return cat
    return None


def object_key(folder):
    '''BimArt reads the category as the first "_" token of a sequence name, so the key has no "_".'''
    return re.sub(r"[^A-Za-z0-9]+", "-", folder).strip("-")


def motion_name(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def held_mask(hand_state):
    '''[T] bool: at least one hand attached.'''
    return (np.asarray(hand_state) == ATTACHED).any(1)


def crop_range(hand_state, margin=MARGIN):
    '''Frames to keep, [lo, hi] inclusive, in the clip's own frame numbers.

    The span runs from `margin` frames before the first attached frame to `margin` frames after the last one,
    so the approach from rest at the start and the return to rest at the end are dropped, and everything in
    between is kept (also re-grips and stretches where no hand holds).
    lo is one frame before the span: BimArt reads the frame before each window (global translation reference),
    so saved frame 0 is that reference frame and windows start at saved frame 1.
    Returns None when no hand is ever attached.
    '''
    held = held_mask(hand_state)
    idx = np.where(held)[0]
    if len(idx) == 0:
        return None
    T = len(held)
    start = max(1, idx[0] - margin)
    end = min(T - 1, idx[-1] + margin)
    return int(start - 1), int(end)


def window_starts(hand_state, pred_horizon=PRED_HORIZON, max_no_hand_frac=MAX_NO_HAND_FRAC, first=1):
    '''All window starts s (saved frame numbers) with window [s, s + pred_horizon) inside the saved frames,
    s >= first, and no more than max_no_hand_frac of its frames without an attached hand.'''
    no_hand = (~held_mask(hand_state)).astype(np.int64)
    L = len(no_hand)
    if L - pred_horizon < first:
        return []
    counts = np.convolve(no_hand, np.ones(pred_horizon, np.int64), mode="valid")  # counts[s] for s = 0..L-ph
    limit = max_no_hand_frac * pred_horizon
    return [s for s in range(first, L - pred_horizon + 1) if counts[s] <= limit]


def non_overlapping(starts, pred_horizon=PRED_HORIZON):
    '''Test windows: greedily the earliest kept start, then the next kept start at least one window later.'''
    out, nxt = [], -1
    for s in starts:
        if s >= nxt:
            out.append(s)
            nxt = s + pred_horizon
    return out


def split_windows(hand_state, split, pred_horizon=PRED_HORIZON, max_no_hand_frac=MAX_NO_HAND_FRAC):
    '''Train: every kept start (BimArt slides by one frame). Test: non-overlapping kept windows.'''
    starts = window_starts(hand_state, pred_horizon, max_no_hand_frac)
    return starts if split == "train" else non_overlapping(starts, pred_horizon)


def load_split(base_dir):
    with open(os.path.join(base_dir, SPLIT_NAME)) as f:
        return json.load(f)


FEATURE_SUFFIXES = ("_processed_hand_features.npy", "_processed_obj_features.npy")


def processed_paths(base_dir, rel):
    '''rel = "<object key>/<source>/<sequence>" -> (hand features file, object features file).'''
    stem = os.path.join(base_dir, rel)
    return tuple(stem + s for s in FEATURE_SUFFIXES)


def processed_rel(base_dir, path):
    '''A features file of processed_paths -> its rel.'''
    rel = os.path.relpath(path, base_dir)
    for s in FEATURE_SUFFIXES:
        if rel.endswith(s):
            return rel[:-len(s)]
    raise ValueError("not a hoi_gen features file: %s" % path)


def load_object_split(path):
    '''An object split written by object_split.py: {"train": [rels], "test": [rels], "test_objects": {rel: {"set",
    "windows": [starts], ...}}, ...}.'''
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------ ARCTIC (BimArt's own rules, restated)
ARCTIC_CATEGORIES = ["box", "espressomachine", "ketchup", "laptop", "microwave", "mixer", "notebook", "phone",
                     "scissors", "waffleiron", "capsulemachine"]
ARCTIC_BASE_FRAME = 100  # BimArt's base_frame: the first and last frames it skips (T pose)


def arctic_split_files(base_dir, split, kind="obj"):
    '''ARCTIC feature files of one split, by BimArt's rule (dataset/motion_data.py, contact_data.py): per category,
    sorted files, test = the first and the last three, train = the rest.'''
    import glob
    out = []
    for c in ARCTIC_CATEGORIES:
        files = sorted(glob.glob(os.path.join(base_dir, c, "*", "*_processed_%s_features.npy" % kind)))
        test = sorted(np.array(files)[[0, -1, -2, -3]].tolist())
        out += test if split == "test" else sorted(set(files) - set(test))
    return out


def arctic_train_starts(seq_len, pred_horizon=PRED_HORIZON, base_frame=ARCTIC_BASE_FRAME):
    '''BimArt's ARCTIC train windows (end_frame None): every start in [base_frame, seq_len - pred_horizon - base_frame).'''
    return list(range(base_frame, seq_len - pred_horizon - base_frame))


ARCTIC_SEQ_KINDS = ("grab", "use")  # ARCTIC names every sequence <category>_<grab|use>_<NN>[_retake]


def arctic_seq_kind(path):
    '''ARCTIC feature file (or sequence name) -> its kind: "grab" (the object is carried, the joint stays still) or
    "use" (the joint is turned).'''
    kind = os.path.basename(path).split("_")[1]
    assert kind in ARCTIC_SEQ_KINDS, "not an ARCTIC sequence name: %s" % path
    return kind


def kind_arctic_files(files, kinds):
    '''The ARCTIC files whose sequence kind is one of kinds (e.g. ["use"]), in their order; any split.'''
    unknown = set(kinds) - set(ARCTIC_SEQ_KINDS)
    assert not unknown, "unknown ARCTIC sequence kinds %s" % sorted(unknown)
    return [f for f in files if arctic_seq_kind(f) in kinds]


# ------------------------------------------------------------------ held-out object folds (folds.py)
def load_fold(path):
    '''A fold file written by folds.py: {"name", "arctic_holdout": [categories], "hoigen_near_keys": [object keys],
    ...}.'''
    with open(path) as f:
        return json.load(f)


def arctic_category(path):
    '''ARCTIC feature file <base_dir>/<category>/<subject>/<file> -> its category.'''
    return os.path.basename(os.path.dirname(os.path.dirname(path)))


def fold_arctic_files(files, fold, split):
    '''A fold's ARCTIC files, from BimArt's split: "train" drops every sequence of the held-out objects, "test" keeps
    only the held-out objects (their official test sequences, the first and last three).'''
    held = set(fold["arctic_holdout"])
    return [f for f in files if (arctic_category(f) in held) == (split == "test")]


def fold_hoigen_rels(rels, fold, exclude_near):
    '''hoi_gen sequences ("<key>/<source>/<sequence>") of a fold: all of them, or (exclude_near) without the objects
    of the held-out ARCTIC objects' kinds.'''
    if not exclude_near:
        return list(rels)
    drop = set(fold["hoigen_near_keys"])
    return [r for r in rels if r.split("/")[0] not in drop]
