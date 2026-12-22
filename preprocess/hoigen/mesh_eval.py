"""Geometric evaluation on HOI-Gen's original collision/visual triangles."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
import trimesh


PEN_DEPTH_M = 0.01
CONTACT_DISTANCE_M = 0.005


def ray_directions():
    """Fixed, approximately uniform direction pairs on the sphere."""
    index = np.arange(16)
    height = (index + .5) / len(index)
    azimuth = index * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt(1 - height ** 2)
    directions = np.column_stack([radius * np.cos(azimuth), radius * np.sin(azimuth), height])
    return np.stack([directions, -directions], axis=1).astype(np.float32)


RAY_DIRECTIONS = ray_directions()


def face_groups(mesh):
    """Group faces sharing vertices, including at nonmanifold edges."""
    labels = trimesh.graph.connected_component_labels(
        mesh.edges_unique, node_count=len(mesh.vertices)
    )[mesh.faces[:, 0]]
    order = np.argsort(labels, kind="stable")
    cuts = np.flatnonzero(np.diff(labels[order])) + 1
    return np.split(order, cuts)


def clean_mesh(vertices, faces):
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices(digits_vertex=8)
    faces = np.asarray(mesh.faces)
    _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    mesh.update_faces(np.sort(unique))
    mesh.update_faces(mesh.area_faces > 0)
    mesh.remove_unreferenced_vertices()
    return mesh


class Surface:
    def __init__(self, vertices, faces):
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=1)
        self.scene.add_triangles(
            o3d.core.Tensor(np.asarray(vertices, dtype=np.float32)),
            o3d.core.Tensor(np.asarray(faces, dtype=np.uint32)),
        )

    def distance(self, points):
        queries = o3d.core.Tensor(np.ascontiguousarray(points, dtype=np.float32))
        return self.scene.compute_distance(queries, nthreads=1).numpy()

    def contains_deep(self, points, watertight):
        if watertight:
            queries = o3d.core.Tensor(np.ascontiguousarray(points, dtype=np.float32))
            distance = self.scene.compute_signed_distance(queries, nthreads=1, nsamples=5)
            return distance.numpy() < -PEN_DEPTH_M

        # On an imperfect shell, use actual triangle distances for depth.
        # Require odd crossing counts in both directions of a majority of
        # axes. One-sided hits through gaps or from exterior points cannot
        # supply an inside vote.
        beyond_surface = np.flatnonzero(self.distance(points) > PEN_DEPTH_M)
        inside = np.zeros(len(points), dtype=bool)
        for start in range(0, len(beyond_surface), 4096):
            indices = beyond_surface[start:start + 4096]
            rays = np.empty((len(indices), *RAY_DIRECTIONS.shape[:2], 6), dtype=np.float32)
            rays[..., :3] = points[indices, None, None, :]
            rays[..., 3:] = RAY_DIRECTIONS
            counts = self.scene.count_intersections(o3d.core.Tensor(rays), nthreads=1).numpy()
            inside[indices] = (counts % 2 == 1).all(axis=-1).sum(axis=-1) > len(RAY_DIRECTIONS) // 2
        return inside


class Part:
    def __init__(self, vertices, faces):
        mesh = clean_mesh(vertices, faces)
        if len(mesh.faces) == 0:
            raise ValueError("HOI-Gen part has no nondegenerate triangles")
        self.surface = Surface(mesh.vertices, mesh.faces)
        self.solids = []
        self.open_surfaces = []
        for group in face_groups(mesh):
            used, indices = np.unique(mesh.faces[group], return_inverse=True)
            vertices = np.asarray(mesh.vertices[used])
            lower = vertices.min(axis=0) + PEN_DEPTH_M
            upper = vertices.max(axis=0) - PEN_DEPTH_M
            # Even closing an open sheet within its bounds cannot enclose a
            # ball of radius PEN_DEPTH_M if an axis is this thin.
            if np.any(lower >= upper):
                continue
            faces = indices.reshape(-1, 3)
            component = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces)
            )
            surfaces = self.solids if component.is_watertight() else self.open_surfaces
            surfaces.append((lower, upper, Surface(vertices, faces)))

    def penetration_frames(self, points, estimate=False, skip=None):
        """Depth into any component, testing each component independently."""
        penetrating = np.zeros(len(points), dtype=bool)
        eligible = np.ones(len(points), dtype=bool) if skip is None else ~skip
        surfaces = self.open_surfaces if estimate else self.solids
        for lower, upper, surface in surfaces:
            if not eligible.any():
                break
            candidates = ((points > lower) & (points < upper)).all(axis=-1)
            candidates[~eligible] = False
            frame_indices, vertex_indices = np.nonzero(candidates)
            if len(frame_indices):
                deep = surface.contains_deep(points[frame_indices, vertex_indices], watertight=not estimate)
                detected = frame_indices[deep]
                penetrating[detected] = True
                eligible[detected] = False
        return penetrating


@lru_cache(maxsize=4)
def load_template(path):
    with np.load(path) as template:
        sampled = template["verts"]
        sampled_parts = template["parts"]
        vertices = template["mesh_verts"]
        faces = template["mesh_faces"]
        labels = template["mesh_parts"][faces]
        joint_type = str(template.get("joint_type", "revolute"))
    if (not np.isfinite(vertices).all() or not np.isin(labels, [0, 1]).all()
            or not (labels == labels[:, :1]).all()):
        raise ValueError(f"Invalid original HOI-Gen mesh in {path}")
    parts = tuple(Part(vertices, faces[labels[:, 0] == i]) for i in (0, 1))
    return sampled, sampled_parts, parts, joint_type


def score(hoigen_raw_dir, object_id, hands, obj_verts, states, left_vertices, moving, articulating):
    """Count contact and penetration on the source geometry for one window."""
    path = Path(hoigen_raw_dir) / "meta" / "object_vtemplates" / object_id / "template.npz"
    sampled, sampled_parts, (moving_part, fixed_part), joint_type = load_template(path)
    if not all(np.isfinite(x).all() for x in (hands, obj_verts, states)):
        raise ValueError(f"Nonfinite hand vertices or object poses for {object_id}")

    rotation = Rotation.from_rotvec(states[:, 1:4]).as_matrix()
    translation = states[:, None, 4:7]
    # Catch mismatched exports (e.g. gravity versus original ARCTIC frame).
    check = np.unique([0, len(states) // 2, len(states) - 1])
    posed = np.broadcast_to(sampled, (len(check), *sampled.shape)).copy()
    top = sampled_parts == 0
    fixed_points = (hands - translation) @ rotation
    if joint_type == "prismatic":
        posed[:, top, 2] += states[check, :1]
        moving_points = fixed_points.copy()
        moving_points[..., 2] -= states[:, :1]
    else:
        hinge = Rotation.from_rotvec(states[:, :1] * [0, 0, 1]).as_matrix()
        posed[:, top] = posed[:, top] @ hinge[check]
        moving_points = fixed_points @ hinge.transpose(0, 2, 1)
    posed = posed @ rotation[check].transpose(0, 2, 1) + translation[check]
    if posed.shape != obj_verts[check].shape or not np.allclose(posed, obj_verts[check], atol=1e-5, rtol=0):
        raise ValueError(f"The raw HOI-Gen template for {object_id} does not match the saved object vertices")

    confirmed = moving_part.penetration_frames(moving_points) | fixed_part.penetration_frames(fixed_points)
    estimated = moving_part.penetration_frames(moving_points, estimate=True, skip=confirmed)
    estimated |= fixed_part.penetration_frames(fixed_points, estimate=True, skip=confirmed | estimated)

    needs_moving_surface = moving | articulating
    on_moving_part = np.zeros(hands.shape[:2], dtype=bool)
    if needs_moving_surface.any():
        on_moving_part[needs_moving_surface] = (
            moving_part.surface.distance(moving_points[needs_moving_surface]) < CONTACT_DISTANCE_M
        )
    near_moving = on_moving_part.any(axis=1)
    fixed_only = moving & ~near_moving
    contact = int(np.count_nonzero(moving & near_moving))
    if fixed_only.any():
        distances = fixed_part.surface.distance(fixed_points[fixed_only])
        contact += int(np.count_nonzero((distances < CONTACT_DISTANCE_M).any(axis=1)))

    return {
        "pen": int(np.count_nonzero(confirmed | estimated)),
        "pen_frames": len(hands),
        "pen_confirmed": int(confirmed.sum()),
        "pen_estimated": int(estimated.sum()),
        "pen_open_components": len(moving_part.open_surfaces) + len(fixed_part.open_surfaces),
        "con": contact,
        "art": int(np.count_nonzero(articulating & near_moving)),
        "art_left": int(np.count_nonzero(articulating & on_moving_part[:, :left_vertices].any(axis=1))),
        "art_right": int(np.count_nonzero(articulating & on_moving_part[:, left_vertices:].any(axis=1))),
    }
