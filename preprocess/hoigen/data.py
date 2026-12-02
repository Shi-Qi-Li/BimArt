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
'''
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


def load_mesh_dict(base_dir):
    return np.load(os.path.join(base_dir, hu.MESH_DICT_NAME), allow_pickle=True).item()


class HoiGenMotionDataset(motion_data.MotionDataset):
    '''MotionDataset over hoi_gen sequences. cfg["data"]["max_no_hand_frac"] (default 0.5) sets the window rule;
    base_frame and end_frame are not used.'''

    def get_train_test_split(self):
        split = hu.load_split(self.base_dir)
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
            starts = hu.split_windows(process_data["hand_state"], self.split, self.pred_horizon, self.max_no_hand_frac)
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
        split = hu.load_split(self.base_dir)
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
            starts = hu.split_windows(process_data["hand_state"], self.split, self.pred_horizon, self.max_no_hand_frac)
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
