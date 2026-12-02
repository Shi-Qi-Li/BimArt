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


def processed_paths(base_dir, rel):
    '''rel = "<object key>/<source>/<sequence>" -> (hand features file, object features file).'''
    stem = os.path.join(base_dir, rel)
    return stem + "_processed_hand_features.npy", stem + "_processed_obj_features.npy"
