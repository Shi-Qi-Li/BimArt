'''
BimArt's datasets on the converted hoi_gen data (features.py output). Subclasses of dataset/motion_data.MotionDataset
and dataset/contact_data.ObjectContactData that change only three things:

  * files: the sequences of <base_dir>/split.json (hoi_gen objects are not BimArt's 11 ARCTIC categories);
  * object mesh dict: <base_dir>/mesh_dict_unit_sphere_085_no_recenter.npy (one entry per object key);
  * windows: from each sequence's hand_state instead of base_frame / end_frame. The saved frames are already cropped
    to the hold span (export.py); a window is kept unless more than max_no_hand_frac of its frames have no hand
    attached. Train: every kept start (BimArt slides by one frame). Test: non-overlapping kept windows.

Feature assembly (subsample, contact and global-state features) is BimArt's own, inherited unchanged.
install() swaps these classes into BimArt's modules so its unmodified train / inference scripts use them
(run_bimart.py does this).

ARCTIC in the gravity template frame (arctic_frame.py output, e.g. data/arctic_processed_data_gravity) needs one
change only: the mesh dict, which BimArt loads from assets/, comes from <base_dir> (ArcticFrameMotionDataset,
ArcticFrameContactData; install_arctic() swaps them in). Files, split and windows stay BimArt's own.

hoi_gen + ARCTIC together (MixedMotionDataset, MixedContactData; install_mixed() swaps them in): one dataset made
of the two above, each with its own files, windows and mesh dict, concatenated (natural mix: every window of both,
once). The hoi_gen part comes from the config's base dir, the ARCTIC part (gravity frame, BimArt's own split and
windows) from arctic_base_dir (motion config: data.arctic_base_dir; contact config: arctic_base_dir).

Held-out object folds (folds.py): set_fold(cfg) reads a config's `fold` (a folds.py file; top level in contact
configs, under data in motion configs) and `fold_exclude_near`. With a fold, the ARCTIC datasets keep for training
only the objects not held out (BimArt's own training sequences of those) and for testing only the held-out objects'
official test sequences; the hoi_gen datasets drop the fold's near-kind objects when fold_exclude_near is true.
run_bimart.py calls set_fold for every mode; without a fold key nothing changes.

Object split of the hoi_gen clips (object_split.py, configs/object_split/): set_fold also reads a config's
`hoigen_split` (a splits/*.json file; same places as `fold`). The hoi_gen datasets then take their train and test
sequences from that file instead of <base_dir>/split.json (every clip of the file must have features in base_dir),
and test on the file's chosen windows (a few per test object, each one of BimArt's non-overlapping test windows of the
clip) instead of all of them. Training windows are unchanged (every kept start of the training objects). Mixed
datasets: the hoi_gen part trains on the split's training objects only.

ARCTIC sequence kinds (configs/use_only/): set_fold also reads a config's `arctic_kinds` (same places as `fold`),
a list of ARCTIC's sequence labels to keep, "grab" and / or "use" (from the name, e.g. box_use_01). The ARCTIC
datasets then keep only those sequences, in training and in the test alike, within BimArt's own split (and the fold,
if any); e.g. [use]: 208 of the 257 training and 31 of the 44 test sequences (201 of the 278 test windows).
The hoi_gen datasets are not affected (every hoi_gen clip turns its joint). No key keeps both kinds.
'''
import copy
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.append(p)
import hoigen_utils as hu  # noqa: E402
from dataset import contact_data, motion_data  # noqa: E402


FOLD = {"path": None, "fold": None, "exclude_near": False, "arctic_kinds": None, "hoigen_split_path": None,
        "hoigen_split": None}


def set_fold(cfg):
    '''Use the held-out object fold and the ARCTIC sequence kinds of a config (see the module docstring); {} or no
    such keys clears them.'''
    sub = cfg.get("data") if isinstance(cfg.get("data"), dict) else {}
    path = cfg.get("fold") or sub.get("fold")
    FOLD["path"], FOLD["fold"] = path, (hu.load_fold(path) if path else None)
    FOLD["exclude_near"] = bool(cfg.get("fold_exclude_near") or sub.get("fold_exclude_near"))
    assert FOLD["fold"] or not FOLD["exclude_near"], "fold_exclude_near needs a fold"
    kinds = cfg.get("arctic_kinds") or sub.get("arctic_kinds")
    if isinstance(kinds, str):
        kinds = [kinds]
    if kinds:
        hu.kind_arctic_files([], kinds)  # checks the names
    FOLD["arctic_kinds"] = sorted(kinds) if kinds else None
    split_path = cfg.get("hoigen_split") or sub.get("hoigen_split")
    FOLD["hoigen_split_path"] = split_path
    FOLD["hoigen_split"] = hu.load_object_split(split_path) if split_path else None
    if split_path:
        sp = FOLD["hoigen_split"]
        print("hoi_gen object split %s: %d train / %d test objects, %d chosen test windows"
              % (split_path, len(sp["train"]), len(sp["test"]), sum(len(o["windows"]) for o in sp["test_objects"].values())))
    if path:
        print("held-out object fold %s (%s): ARCTIC objects %s held out%s"
              % (FOLD["fold"]["name"], path, FOLD["fold"]["arctic_holdout"],
                 ", hoi_gen without %d near-kind objects" % len(FOLD["fold"]["hoigen_near_keys"])
                 if FOLD["exclude_near"] else ""))
    if kinds:
        print("ARCTIC sequence kinds %s only (training and test)" % FOLD["arctic_kinds"])


def fold_split(split):
    '''hoi_gen split.json under the current object split (it replaces the lists; every clip it names must be in
    split.json, i.e. have features) and fold.'''
    sp = FOLD["hoigen_split"]
    if sp:
        missing = sorted((set(sp["train"]) | set(sp["test"])) - set(split["train"]) - set(split["test"]))
        assert not missing, "%d clips of %s have no features here, e.g. %s" % (len(missing), FOLD["hoigen_split_path"],
                                                                           missing[:3])
        split = dict(split, train=list(sp["train"]), test=list(sp["test"]))
    if not FOLD["fold"]:
        return split
    return dict(split, **{s: hu.fold_hoigen_rels(split[s], FOLD["fold"], FOLD["exclude_near"]) for s in ("train", "test")})


def hoigen_windows(base_dir, path, hand_state, split, pred_horizon, max_no_hand_frac):
    '''A hoi_gen sequence's window starts: hu.split_windows, or in the test of an object split its chosen windows
    (each must be one of the sequence's test windows). path: its hand or object features file.'''
    starts = hu.split_windows(hand_state, split, pred_horizon, max_no_hand_frac)
    sp = FOLD["hoigen_split"]
    if split != "test" or not sp:
        return starts
    rel = hu.processed_rel(base_dir, path)
    chosen = sp["test_objects"][rel]["windows"]
    wrong = sorted(set(chosen) - set(starts))
    assert not wrong, "%s: chosen test windows %s are not test windows here (window rule or data changed?)" % (rel, wrong)
    return list(chosen)


def fold_arctic(data_files):
    '''BimArt's ARCTIC data_files ({split: {file type: [files]}}) under the current fold and sequence kinds, in place.'''
    if not FOLD["fold"] and not FOLD["arctic_kinds"]:
        return
    for s, types in data_files.items():
        for t in types:
            if FOLD["fold"]:
                types[t] = hu.fold_arctic_files(types[t], FOLD["fold"], s)
            if FOLD["arctic_kinds"]:
                types[t] = hu.kind_arctic_files(types[t], FOLD["arctic_kinds"])
    what = ", ".join(w for w in ("fold %s" % FOLD["fold"]["name"] if FOLD["fold"] else "",
                                 "%s sequences" % "+".join(FOLD["arctic_kinds"]) if FOLD["arctic_kinds"] else "") if w)
    print("%s: ARCTIC %s" % (what, ", ".join(
        "%s %d sequences" % (s, len(next(iter(types.values())))) for s, types in data_files.items())))


def load_mesh_dict(base_dir):
    return np.load(os.path.join(base_dir, hu.MESH_DICT_NAME), allow_pickle=True).item()


def load_arctic_mesh_dict(base_dir):
    '''ARCTIC's mesh dict for the features in base_dir: the folder's own (re-framed data, arctic_frame.py), or BimArt's
    assets/ one when the folder has none (BimArt's original data/arctic_processed_data).'''
    if os.path.exists(os.path.join(base_dir, hu.MESH_DICT_NAME)):
        return load_mesh_dict(base_dir)
    from utils import data_util
    return data_util.load_unit_mesh_dict()


class HoiGenMotionDataset(motion_data.MotionDataset):
    '''MotionDataset over hoi_gen sequences. cfg["data"]["max_no_hand_frac"] (default 0.5) sets the window rule;
    base_frame and end_frame are not used.'''

    def get_train_test_split(self):
        split = fold_split(hu.load_split(self.base_dir))
        self.max_no_hand_frac = self.cfg["data"].get("max_no_hand_frac", hu.MAX_NO_HAND_FRAC)
        self.category_list = sorted({rel.split("/")[0] for s in ("train", "test") for rel in split[s]})
        self.data_files = {}
        for s in ("train", "test"):
            paths = [hu.processed_paths(self.base_dir, rel) for rel in split[s]]
            self.data_files[s] = {"hand_process_files": [h for h, _ in paths],
                                  "obj_process_files": [o for _, o in paths]}
        self.mesh_dict = load_mesh_dict(self.base_dir)
        print("hoi_gen split: %d train, %d test sequences" % (len(split["train"]), len(split["test"])))

    def load_all_files(self):
        '''MotionDataset.load_all_files with windows from hand_state.'''
        process_data_all, obj_process_data_all, indices = [], [], []
        files = self.data_files[self.split]
        for file_idx, hand_file in enumerate(files["hand_process_files"]):
            filename = hand_file.split("/")[-1].split("_processed_hand_features")[0]
            subject_name = hand_file.split("/")[-2]
            process_data = np.load(hand_file, allow_pickle=True).item()
            starts = hoigen_windows(self.base_dir, hand_file, process_data["hand_state"], self.split, self.pred_horizon,
                                    self.max_no_hand_frac)
            indices += [{"file_idx": file_idx, "subsequence_idx": s, "filename": filename,
                         "subject_name": subject_name} for s in starts]
            process_data_all.append(process_data)
            obj_process_data_all.append(np.load(files["obj_process_files"][file_idx], allow_pickle=True).item())
        self.process_data_all = process_data_all
        self.obj_process_data_all = obj_process_data_all
        if self.split == "train":
            np.random.shuffle(indices)
        print("hoi_gen %s: %d sequences, %d windows" % (self.split, len(process_data_all), len(indices)))
        self.indices = indices


class HoiGenContactData(contact_data.ObjectContactData):
    '''ObjectContactData over hoi_gen sequences (BimArt's contact prior). base_frame and end_frame are not used.'''
    max_no_hand_frac = hu.MAX_NO_HAND_FRAC

    def __get_file_paths__(self):
        split = fold_split(hu.load_split(self.base_dir))
        self.category_list = sorted({rel.split("/")[0] for s in ("train", "test") for rel in split[s]})
        self.data_files = {s: {"process_files": [hu.processed_paths(self.base_dir, rel)[1] for rel in split[s]]}
                           for s in ("train", "test")}
        self.mesh_dict = load_mesh_dict(self.base_dir)  # the base __init__ loaded ARCTIC's before calling this

    def load_data(self):
        '''ObjectContactData.load_data with windows from hand_state.'''
        indices = []
        self.process_data_all = []
        for f, path in enumerate(self.data_files[self.split]["process_files"]):
            process_data = np.load(path, allow_pickle=True).item()
            filename = path.split("/")[-1].split("_processed_obj_features")[0]
            subject_name = path.split("/")[-2]
            starts = hoigen_windows(self.base_dir, path, process_data["hand_state"], self.split, self.pred_horizon,
                                    self.max_no_hand_frac)
            indices += [{"file_idx": f, "subsequence_idx": s, "subject_name": subject_name, "filename": filename}
                        for s in starts]
            self.process_data_all.append(process_data)
        np.random.shuffle(indices)
        self.indices = indices
        print("hoi_gen contact %s: %d sequences, %d windows" % (self.split, len(self.process_data_all), len(indices)))


def install():
    '''Make BimArt's scripts build these datasets: they call motion_data.MotionDataset(...) and
    contact_prior_util.load_contact_dataset (which uses its imported name ObjectContactData).'''
    from contact_prior import contact_prior_util
    motion_data.MotionDataset = HoiGenMotionDataset
    contact_data.ObjectContactData = HoiGenContactData
    contact_prior_util.ObjectContactData = HoiGenContactData


class ArcticFrameMotionDataset(motion_data.MotionDataset):
    '''BimArt's MotionDataset on re-framed ARCTIC data (arctic_frame.py): the mesh dict comes from <base_dir>.'''

    def get_train_test_split(self):
        super().get_train_test_split()
        self.mesh_dict = load_arctic_mesh_dict(self.base_dir)
        fold_arctic(self.data_files)


class ArcticFrameContactData(contact_data.ObjectContactData):
    '''BimArt's ObjectContactData on re-framed ARCTIC data (arctic_frame.py): the mesh dict comes from <base_dir>.'''

    def __get_file_paths__(self):
        super().__get_file_paths__()
        self.mesh_dict = load_arctic_mesh_dict(self.base_dir)  # the base __init__ loaded assets/' before calling this
        fold_arctic(self.data_files)


def install_arctic():
    '''As install(), for ARCTIC data re-framed by arctic_frame.py.'''
    from contact_prior import contact_prior_util
    motion_data.MotionDataset = ArcticFrameMotionDataset
    contact_data.ObjectContactData = ArcticFrameContactData
    contact_prior_util.ObjectContactData = ArcticFrameContactData



def _merge(parts, names):
    '''Concatenate datasets built by BimArt's classes: their per-sequence data lists and window indices (file_idx
    shifted), mesh dicts (keys must not collide) and category lists. Returns (lists by attribute, indices, mesh
    dict, categories, windows per part).'''
    lists = {n: [] for n in names}
    indices, mesh, cats, counts = [], {}, [], []
    for d in parts:
        off = len(lists[names[0]])  # sequences of the parts before this one
        for n in names:
            lists[n] += getattr(d, n)
        indices += [dict(ix, file_idx=ix["file_idx"] + off) for ix in d.indices]
        clash = set(mesh) & set(d.mesh_dict)
        assert not clash, "mesh dict keys in both parts: %s" % sorted(clash)[:5]
        mesh.update(d.mesh_dict)
        cats += list(d.category_list)
        counts.append(len(d.indices))
    return lists, indices, mesh, cats, counts


class MixedMotionDataset(motion_data.MotionDataset):
    '''hoi_gen (cfg data.base_dir) + ARCTIC in the gravity frame (cfg data.arctic_base_dir), natural mix.'''

    def __init__(self, cfg, split, return_aux_info=True):
        cfg_a = copy.deepcopy(cfg)
        cfg_a["data"]["base_dir"] = cfg["data"]["arctic_base_dir"]
        parts = [HoiGenMotionDataset(cfg, split, return_aux_info), ArcticFrameMotionDataset(cfg_a, split, return_aux_info)]
        self.__dict__.update(parts[0].__dict__)  # cfg, horizon, hand indices, MANO layer, ... (same for both parts)
        lists, self.indices, self.mesh_dict, self.category_list, counts = _merge(
            parts, ["process_data_all", "obj_process_data_all"])
        self.process_data_all, self.obj_process_data_all = lists["process_data_all"], lists["obj_process_data_all"]
        self.data_files = {s: {k: parts[0].data_files[s][k] + parts[1].data_files[s][k] for k in parts[0].data_files[s]}
                           for s in parts[0].data_files}
        self.hoigen_file_count = len(parts[0].process_data_all)
        self.mix = {"hoi_gen": counts[0], "arctic": counts[1]}
        if split == "train":
            np.random.shuffle(self.indices)
        print("mixed %s: hoi_gen %d + ARCTIC %d windows (%d sequences)"
              % (split, counts[0], counts[1], len(self.process_data_all)))


class MixedContactData(contact_data.ObjectContactData):
    '''hoi_gen (base_dir) + ARCTIC in the gravity frame (arctic_base_dir, set from the config by install_mixed(),
    since BimArt's contact_prior_util.load_contact_dataset passes only base_dir), natural mix.'''
    arctic_base_dir = None

    def __init__(self, split="train", base_dir="data/hoigen_processed_data", end_frame=None, pred_horizon=64,
                 base_frame=100, return_aux_info=False):
        assert self.arctic_base_dir, "MixedContactData.arctic_base_dir is not set (run through install_mixed())"
        parts = [HoiGenContactData(split, base_dir, end_frame, pred_horizon, base_frame, return_aux_info),
                 ArcticFrameContactData(split, self.arctic_base_dir, end_frame, pred_horizon, base_frame, return_aux_info)]
        self.__dict__.update(parts[0].__dict__)
        lists, self.indices, self.mesh_dict, self.category_list, counts = _merge(parts, ["process_data_all"])
        self.process_data_all = lists["process_data_all"]
        self.data_files = {s: {"process_files": parts[0].data_files[s]["process_files"] + parts[1].data_files[s]["process_files"]}
                           for s in parts[0].data_files}
        self.hoigen_file_count = len(parts[0].process_data_all)
        self.mix = {"hoi_gen": counts[0], "arctic": counts[1]}
        np.random.shuffle(self.indices)
        print("mixed contact %s: hoi_gen %d + ARCTIC %d windows (%d sequences)"
              % (split, counts[0], counts[1], len(self.process_data_all)))


def install_mixed(cfg):
    '''As install(), for hoi_gen + ARCTIC training. cfg: the training config (its arctic_base_dir).'''
    from contact_prior import contact_prior_util
    MixedContactData.arctic_base_dir = cfg.get("arctic_base_dir") or cfg.get("data", {}).get("arctic_base_dir")
    motion_data.MotionDataset = MixedMotionDataset
    contact_data.ObjectContactData = MixedContactData
    contact_prior_util.ObjectContactData = MixedContactData
