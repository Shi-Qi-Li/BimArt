import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from preprocess.hoigen import mesh_eval


class MeshEvaluationTest(unittest.TestCase):
    def test_prismatic_contact_uses_the_translated_moving_surface(self):
        moving = trimesh.creation.box(extents=[.1] * 3)
        fixed = moving.copy()
        fixed.apply_translation([-.2, 0, 0])
        mesh = trimesh.util.concatenate([moving, fixed])
        parts = np.repeat([0, 1], [len(moving.vertices), len(fixed.vertices)])
        states = np.array([[.12, .3, -.2, .1, .2, .1, .3], [-.09, .1, .2, -.3, .1, .4, .3]])
        poses = []
        hands = []
        for j, *state in states:
            rotation = Rotation.from_rotvec(state[:3])
            verts = mesh.vertices.copy()
            verts[parts == 0, 2] += j
            poses.append(rotation.apply(verts) + state[3:])
            hands.append(rotation.apply([[.052, 0, j], [0, 0, j]]) + state[3:])

        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "meta" / "object_vtemplates" / "test" / "template.npz"
            template.parent.mkdir(parents=True)
            np.savez(template, verts=mesh.vertices, parts=parts, mesh_verts=mesh.vertices,
                     mesh_faces=mesh.faces, mesh_parts=parts, joint_type="prismatic")
            eligible = np.ones(len(states), dtype=bool)
            result = mesh_eval.score(tmp, "test", np.array(hands), np.array(poses), states, 1, eligible, eligible)
        self.assertEqual(result["pen_confirmed"], 2)
        self.assertEqual(result["con"], 2)
        self.assertEqual(result["art_left"], 2)
        self.assertEqual(result["art_right"], 0)

    def test_contact_depth_and_moving_part_in_world_coordinates(self):
        moving_mesh = trimesh.creation.box(extents=[.1] * 3)
        moving_mesh.apply_translation([.1, 0, 0])
        fixed_mesh = trimesh.creation.box(extents=[.1] * 3)
        fixed_mesh.apply_translation([-.2, 0, 0])
        mesh = trimesh.util.concatenate([moving_mesh, fixed_mesh])
        parts = np.repeat([0, 1], [len(moving_mesh.vertices), len(fixed_mesh.vertices)])

        states = np.array([
            [0., .28, -.11, .27, .2, .1, .3],
            [.3, .28, -.11, .27, .2, .2, .3],
            [.6, .28, -.11, .27, .2, .3, .3],
            [.9, .28, -.11, .27, .2, .4, .3],
        ])

        def world(points, frame, moving):
            angle, *state = states[frame]
            if moving:
                points = Rotation.from_rotvec([0, 0, -angle]).apply(points)
            return Rotation.from_rotvec(state[:3]).apply(points) + state[3:]

        objects = np.stack([
            np.concatenate([world(moving_mesh.vertices, i, True), world(fixed_mesh.vertices, i, False)])
            for i in range(len(states))
        ])
        far = [1, 1, 1]
        hands = np.array([
            [world([.1, 0, 0], 0, True), far],
            [world([-.146, 0, 0], 1, False), far],
            [far, world([.153, 0, 0], 2, True)],
            [far, far],
        ])
        eligible = np.array([True, True, True, False])
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "meta" / "object_vtemplates" / "test" / "template.npz"
            template.parent.mkdir(parents=True)
            np.savez(template, verts=mesh.vertices, parts=parts, mesh_verts=mesh.vertices,
                     mesh_faces=mesh.faces, mesh_parts=parts)
            result = mesh_eval.score(tmp, "test", hands, objects, states, 1, eligible, eligible)
            self.assertEqual(result, {
                "pen": 1, "pen_frames": 4, "pen_confirmed": 1, "pen_estimated": 0, "pen_open_components": 0,
                "con": 2, "art": 1, "art_left": 0, "art_right": 1,
            })
            # Open the moving component and rescore the same posed hands.
            # The only deep vertex is now detected by the open-mesh estimate.
            mesh_eval.load_template.cache_clear()
            keep = (mesh.face_normals[:, 2] < .9) | (parts[mesh.faces[:, 0]] == 1)
            np.savez(template, verts=mesh.vertices, parts=parts, mesh_verts=mesh.vertices,
                     mesh_faces=mesh.faces[keep], mesh_parts=parts)
            estimate = mesh_eval.score(tmp, "test", hands, objects, states, 1, eligible, eligible)
            self.assertEqual(estimate, dict(result, pen_confirmed=0, pen_estimated=1, pen_open_components=1))
            with self.assertRaisesRegex(ValueError, "does not match"):
                mesh_eval.score(tmp, "test", hands, objects + .01, states, 1, eligible, eligible)

    def test_open_shell_estimates_interior_and_rejects_shallow_and_outside_points(self):
        mesh = trimesh.creation.box(extents=[.1] * 3)
        mesh.update_faces(mesh.face_normals[:, 2] < .9)
        part = mesh_eval.Part(mesh.vertices, mesh.faces)
        self.assertEqual(len(part.open_surfaces), 1)
        points = np.array([[[0., 0., 0.]], [[.046, 0., 0.]], [[.054, 0., 0.]]])
        np.testing.assert_array_equal(part.penetration_frames(points, estimate=True), [True, False, False])
        distance = part.surface.distance(np.array([[.054, 0, 0]]))
        np.testing.assert_allclose(distance, [.004], atol=1e-7)

    def test_open_corner_does_not_fill_empty_space(self):
        mesh = trimesh.creation.box(extents=[.1] * 3)
        mesh.update_faces((mesh.face_normals > .9).any(axis=1))
        part = mesh_eval.Part(mesh.vertices, mesh.faces)
        self.assertEqual(len(part.open_surfaces), 1)
        self.assertFalse(part.penetration_frames(np.zeros((1, 1, 3)), estimate=True)[0])

    def test_overlapping_closed_components_do_not_cancel(self):
        first_mesh = trimesh.creation.box(extents=[.1] * 3)
        second_mesh = first_mesh.copy()
        second_mesh.apply_translation([.04, 0, 0])
        meshes = trimesh.util.concatenate([first_mesh, second_mesh])
        part = mesh_eval.Part(meshes.vertices, meshes.faces)
        self.assertEqual(len(part.open_surfaces), 0)
        points = np.array([[[.02, 0, 0]], [[-.06, 0, 0]]])
        np.testing.assert_array_equal(part.penetration_frames(points), [True, False])


if __name__ == "__main__":
    unittest.main()
