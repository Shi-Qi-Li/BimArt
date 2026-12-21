import unittest

import numpy as np

from preprocess.hoigen import export, features
from preprocess.hoigen import hoigen_utils as hu
from utils import data_util


def random_object(seed, n=300, frames=6, slide=0.1):
    rng = np.random.default_rng(seed)
    verts = rng.normal(scale=0.1, size=(n, 3))
    parts = (rng.random(n) < 0.4).astype(np.int64)
    state = np.concatenate([rng.uniform(-slide, slide, (frames, 1)), rng.normal(size=(frames, 3)),
                            rng.normal(scale=0.3, size=(frames, 3))], 1)
    return verts, parts, state


class SliderPosingTest(unittest.TestCase):
    def test_not_slid_is_bimarts_posing(self):
        verts, parts, state = random_object(0)
        state[:, 0] = 0
        np.testing.assert_allclose(hu.slide_verts_to_world_batch(verts, parts, state),
                                   data_util.object_verts_to_world_batch(verts, parts, state), atol=1e-12)

    def test_top_part_slides_along_z_then_the_object_moves(self):
        verts, parts, state = random_object(1)
        slid = hu.slide_verts_to_world_batch(verts, parts, state)
        for t, s in enumerate(state):
            moved = verts.copy()
            moved[parts == 0] += [0, 0, s[0]]
            whole = data_util.object_verts_to_world(moved, np.ones(len(verts), np.int64), np.r_[0.0, s[1:]])
            np.testing.assert_allclose(slid[t], whole, atol=1e-12)

    def test_export_check_poses_the_same_way(self):
        verts, parts, state = random_object(2)
        np.testing.assert_allclose(export.bimart_pose(verts, parts, state, slider=True),
                                   hu.slide_verts_to_world_batch(verts, parts, state), atol=1e-12)


class SliderUnitSphereTest(unittest.TestCase):
    def test_scale_covers_the_whole_travel(self):
        verts, parts, state = random_object(3)
        verts[parts == 0] += [0, 0, 0.05]
        slide = np.linspace(0.02, 0.4, 20)    # a long slide that starts away from rest
        entry = features.unit_entry({"verts": verts, "faces": np.zeros((0, 3), np.int64), "parts": parts,
                                     "num_feature_verts": len(verts)}, slide)
        self.assertEqual(entry["joint_type"], "prismatic")
        self.assertEqual(entry["slide_range"], [0.0, 0.4])
        art = np.zeros((len(slide), 7))
        art[:, 0] = slide * entry["scale"]   # the slide shrinks with the template (features.features)
        radius = np.linalg.norm(hu.slide_verts_to_world_batch(entry["verts"], parts, art), axis=2).max()
        self.assertLessEqual(radius, 0.85 + 1e-12)
        self.assertAlmostEqual(hu.slide_radius(entry["verts"], parts, 0.0, 0.4 * entry["scale"]), 0.85, places=12)
        self.assertLess(entry["scale"], 0.85 / np.linalg.norm(verts, axis=1).max())   # smaller than at rest

    def test_hinge_entry_is_unchanged(self):
        verts, parts, _ = random_object(4)
        entry = features.unit_entry({"verts": verts, "faces": np.zeros((0, 3), np.int64), "parts": parts,
                                     "num_feature_verts": len(verts)})
        self.assertNotIn("joint_type", entry)
        self.assertAlmostEqual(np.linalg.norm(entry["verts"], axis=1).max(), 0.85, places=12)


if __name__ == "__main__":
    unittest.main()
