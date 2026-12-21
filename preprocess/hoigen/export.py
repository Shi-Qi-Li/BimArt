'''
Step 1 of 2: export hoi_gen MANO motions in ARCTIC's raw layout for BimArt. Run in the conda env `art` (it uses
hoi_gen's own URDF loader and MANO model), from the BimArt root:

    python preprocess/hoigen/export.py --workers 24

Only clips where exactly one object joint moves and that joint is revolute or continuous are exported: BimArt's
object state is ARCTIC's 7 numbers per frame [angle, axis-angle rotation, translation in mm], a two-part template
whose top part turns about the template's z axis through its origin.

--joint_type prismatic exports the slider clips instead (one moving joint, prismatic), to data/hoigen_raw_prismatic:
the same layout and 7 numbers, but state[0] is the slider's displacement in metres and the top part moves by
state[0] along the template's z axis (0 = closed; z = the way it opens, or up for vertical slides; see
slider_frame). BimArt itself only turns the top part, so these clips need a slider branch in BimArt
(utils/data_util.object_verts_to_world and what calls it) before features.py can use them; features.py refuses them
until then. Presses are skipped (travel under
hoigen_utils.SLIDE_MIN_TRAVEL, or no test window moving SLIDE_MIN_WINDOW_TRAVEL): the clips are exactly those of
prismatic_split.py. template.npz carries joint_type "prismatic" (hinge templates have no joint_type), info.json's
clip row the joint's type as always.

Per clip (see README.md in this folder):
  * object: geometry from hoi_gen.assets.urdf.load_object (collision meshes, else visual), the same surface the
    hands were generated against. Template frame (--template_frame, see template_frame()): origin on the hinge,
    z along it with ARCTIC's conventions (vertical hinges point up, otherwise a positive angle opens the part,
    angle 0 = closed; closed is read from the shape, never from the pose the clip starts in); by default ("gravity") the turn about the hinge is fixed by the world at rest: horizontal
    hinges get y = world up, vertical hinges x = toward the person. arctic_frame.py re-frames ARCTIC the same way.
    Part 0 (top) = the moving joint's child subtree, part 1 (bottom) = every other link. The template is like
    ARCTIC's: its vertices are N points sampled evenly over the surface (area-weighted pool, then farthest-point
    sampling; at least MIN_PART per part) and its faces a mesh on exactly those points (sample_mesh), so BimArt's BPS, contacts, guidance, refinement and
    metrics all see the same ~1 cm-resolution surface. template.npz also keeps the original mesh (mesh_*).
  * hands: MANO params with the hand pose made relative to MANO's mean pose (BimArt's layer has flat_hand_mean
    False; hoi_gen stores the absolute pose).
  * world frame (--world): ARCTIC's by default (z up, person facing -y), the frame of BimArt's test set; hoi_gen's
    world (y up, facing +z) is turned +90 deg about x. Object poses and MANO root rotation/translation are rotated
    (rotate_mano); everything in the object's frame (template, hand features) is unchanged.
  * frames: cropped to the hold span (hoigen_utils.crop_range), plus the hand_state of the kept frames.
  * checks: posed sample points and MANO vertices at three frames, rebuilt independently, for features.py to
    compare against what BimArt's own functions produce.
'''
import argparse
import glob
import json
import os
import pickle
import sys
import time
import traceback
import zlib
from multiprocessing import Pool

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.append(HERE)
import hoigen_utils as hu  # noqa: E402

MOVE_TOL = 1e-3     # a joint "moves" when its qpos range exceeds this (rad or m)
RIGID_TOL = MOVE_TOL  # links must stay fixed to the base or to the moving child within this (pose entries, m / rad):
                      # the same bar as "not moving", so a key pressed by under 1 mm counts as static (it is posed
                      # at its first-frame position; the row's rigid_err says by how much it moved)
POSE_TOL = 1e-4     # template + state must reproduce the posed object to this (m)
MIN_PART = 512      # BimArt puts 512 basis points on each part
WELD_TOL = 1e-6     # m: vertices closer than this are one vertex when building the sample mesh
# hoi_gen's world is y up with the person facing +z; ARCTIC's is z up with the subject facing -y (SMPL-X body
# axes in ARCTIC's raw_seqs). +90 deg about x maps one onto the other (y -> z, z -> -y). BimArt reads the object's
# world rotation and translation, so the training data must use the frame of the data it is tested on.
WORLDS = {"arctic": R.from_euler("x", 90, degrees=True).as_matrix(), "hoigen": np.eye(3)}
WORLD_UP = {"arctic": np.array([0.0, 0.0, 1.0]), "hoigen": np.array([0.0, 1.0, 0.0])}
TOWARD_PERSON = {"arctic": np.array([0.0, 1.0, 0.0]), "hoigen": np.array([0.0, 0.0, -1.0])}  # object -> person
VERTICAL_COS = hu.VERTICAL_COS  # a hinge within 45 deg of up counts as vertical
TEMPLATE_FRAMES = ("gravity", "arctic_original", "arctic_random", "urdf")
ARCTIC_FRAMES = os.path.join(HERE, "arctic_frames.json")  # ARCTIC's own frames relative to the gravity rule (arctic_frame.py)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mano_dir", default="/data/lishiqi/art/hoi_gen/_DATA/hoi_gen_motion_data_mano",
                   help="hoi_gen MANO motions: <folder>/<name>_mano.npz")
    p.add_argument("--joint_type", choices=sorted(JOINT_TYPES), default="hinge",
                   help="hinge: clips whose moving joint is revolute or continuous (BimArt's object); "
                        "prismatic: slider clips (state[0] = displacement in m, see the module doc)")
    p.add_argument("--out", default=None, help="output, ARCTIC raw layout (default data/hoigen_raw, or "
                                               "data/hoigen_raw_prismatic with --joint_type prismatic)")
    p.add_argument("--num_points", type=int, default=4000, help="surface samples per object (BimArt's features)")
    p.add_argument("--margin", type=int, default=hu.MARGIN, help="frames kept around the hold span")
    p.add_argument("--world", choices=sorted(WORLDS), default="arctic",
                   help="world frame of the output: arctic = z up, person facing -y (default); hoigen = as stored")
    p.add_argument("--template_frame", choices=TEMPLATE_FRAMES, default="gravity",
                   help="template axes (see template_frame): gravity = ARCTIC's hinge conventions + the turn about the "
                        "hinge fixed by world up / the person's side at rest (default; arctic_frame.py applies the same "
                        "rule to ARCTIC); arctic_original = for training with ARCTIC in its original frame: the turn that "
                        "lines the shape up with ARCTIC's corresponding object, random for objects without one; arctic_random = the same hinge conventions + a random turn per object; "
                        "urdf = the earliest rule (z = -joint axis, x from the base frame)")
    p.add_argument("--arctic_raw", default="data/arctic_raw",
                   help="ARCTIC's raw data (meta/object_vtemplates), the shapes arctic_original lines up with")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--limit", type=int, default=0, help="export only the first N usable clips (0 = all)")
    p.add_argument("--only", nargs="*", default=None, help="folder names to export")
    p.add_argument("--force", action="store_true", help="redo clips whose output exists")
    args = p.parse_args()
    if args.out is None:
        args.out = "data/hoigen_raw_prismatic" if args.joint_type == "prismatic" else "data/hoigen_raw"
    return args


# ------------------------------------------------------------------ geometry
def rot4(axis, angles):
    '''[T, 4, 4] rotations by `angles` about the unit `axis` (no translation).'''
    from hoi_gen.assets.urdf import rodrigues
    M = np.broadcast_to(np.eye(4), (len(angles), 4, 4)).copy()
    M[:, :3, :3] = rodrigues(axis, angles)
    return M


def trans4(axis, dists):
    '''[T, 4, 4] translations by `dists` along the unit `axis`.'''
    M = np.broadcast_to(np.eye(4), (len(dists), 4, 4)).copy()
    M[:, :3, 3] = np.asarray(axis)[None] * np.asarray(dists)[:, None]
    return M


def transform(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def fps(points, n, rng):
    '''Indices of n points chosen by farthest-point sampling.'''
    sel = np.empty(n, np.int64)
    sel[0] = rng.integers(len(points))
    d = ((points - points[sel[0]]) ** 2).sum(1)
    for i in range(1, n):
        sel[i] = int(d.argmax())
        d = np.minimum(d, ((points - points[sel[i]]) ** 2).sum(1))
    return sel


def weld(verts, faces, tol=WELD_TOL):
    '''Merge vertices closer than tol (flat-shaded meshes repeat a vertex per face) and drop collapsed faces.'''
    _, first, inv = np.unique(np.round(verts / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = inv.reshape(-1)[faces]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return verts[first], f[keep]


def sample_mesh(verts, faces, n, seed):
    '''n points spread evenly over the surface, and a triangle mesh whose vertices are exactly those points.

    Points: an area-weighted random pool, then farthest-point sampling. Mesh: the surface is welded and subdivided
    to edges under a quarter of the point spacing; each fine vertex takes the label of its geodesically nearest
    point (multi-source Dijkstra over the fine mesh, so labels never jump across a thin wall); every fine triangle
    whose corners carry three different labels gives the triangle between those three points (the dual of the
    restricted Voronoi diagram, as in ACVD remeshing). Pieces too small to receive three points get no faces. When
    that mesh covers the surface poorly (thin strips), a second one from Euclidean same-facing labels is tried and
    the better one kept. Returns points [n, 3], faces [F, 3] and quality numbers.
    '''
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    v, f = weld(verts, faces)
    area = trimesh.Trimesh(v, f, process=False).area
    spacing = np.sqrt(area / n)
    v, f = trimesh.remesh.subdivide_to_size(v, f, max_edge=spacing / 4, max_iter=30)
    v, f = weld(v, f)
    fine = trimesh.Trimesh(v, f, process=False)
    pool, pool_face = trimesh.sample.sample_surface(fine, max(30 * n, 30000), seed=seed)
    sel = fps(np.asarray(pool, np.float64), n, np.random.default_rng(seed))
    pts, pts_face = np.asarray(pool, np.float64)[sel], pool_face[sel]
    nv = len(v)
    e = fine.edges_unique
    s_nodes = np.repeat(np.arange(n), 3) + nv
    s_verts = f[pts_face].reshape(-1)
    rows = np.concatenate([e[:, 0], s_nodes])
    cols = np.concatenate([e[:, 1], s_verts])
    w = np.concatenate([fine.edges_unique_length, np.linalg.norm(pts.repeat(3, 0) - v[s_verts], axis=1)]) + 1e-12
    graph = coo_matrix((w, (rows, cols)), shape=(nv + n, nv + n)).tocsr()
    _, _, src = dijkstra(graph, directed=False, indices=np.arange(nv, nv + n), min_only=True,
                         return_predecessors=True)
    probe = np.asarray(pool, np.float64)[np.random.default_rng(seed + 1).choice(len(pool), min(20000, len(pool)), replace=False)]

    def mesh_from(label):
        L = label[f]
        ok = (L >= 0).all(1) & (L[:, 0] != L[:, 1]) & (L[:, 1] != L[:, 2]) & (L[:, 0] != L[:, 2])
        tri = L[ok]
        _, first = np.unique(np.sort(tri, 1), axis=0, return_index=True)
        faces_ = tri[np.sort(first)]
        if len(faces_):  # quality: distance from the original surface to the new mesh
            _, dist, _ = trimesh.proximity.closest_point(trimesh.Trimesh(pts, faces_, process=False), probe)
        else:
            dist = np.full(len(probe), np.inf)
        return faces_, {"faces": int(len(faces_)), "points_without_faces": int(n - len(np.unique(faces_))),
                        "surface_to_mesh_mean_mm": float(1000 * dist.mean()),
                        "surface_to_mesh_p99_mm": float(1000 * np.percentile(dist, 99)),
                        "surface_to_mesh_max_mm": float(1000 * dist.max())}

    out_faces, q = mesh_from(np.where(src[:nv] >= nv, src[:nv] - nv, -1))
    q["labels"] = "geodesic"
    if q["surface_to_mesh_p99_mm"] > 1000 * spacing or q["points_without_faces"] > 0.01 * n:
        # Strips narrower than the point spacing (frames, rims, strings) get no faces from geodesic labels: across
        # such a strip the regions are slabs and no fine triangle meets three of them. Euclidean labels, among the
        # points whose surface faces the same way (so the two sides of a thin wall stay apart), merge features
        # closer than the spacing into one band instead. Keep whichever mesh covers the original surface better.
        from scipy.spatial import cKDTree
        k = min(16, n)
        _, idx = cKDTree(pts).query(v, k=k)
        idx = idx.reshape(len(v), k)
        facing = (fine.vertex_normals[:, None, :] * fine.face_normals[pts_face][idx]).sum(-1) > 0
        pick = np.where(facing.any(1), facing.argmax(1), 0)
        alt_faces, alt_q = mesh_from(idx[np.arange(len(v)), pick])
        alt_q["labels"] = "euclidean, same facing"
        if alt_q["surface_to_mesh_p99_mm"] < q["surface_to_mesh_p99_mm"]:
            out_faces, q = alt_faces, alt_q
    q.update(spacing_mm=1000 * spacing, fine_faces=int(len(f)))
    return pts, out_faces, q


def bimart_pose(verts, parts, state, slider=False):
    '''utils/data_util.object_verts_to_world_batch, vectorised: state [T, 7] in metres -> [T, V, 3]. slider: the top
    part moves by state[0] along z instead of turning by R_z(-state[0]) (what BimArt's slider branch must do).'''
    out = np.empty((len(state),) + verts.shape)
    for t, s in enumerate(state):
        v = verts.copy()
        if slider:
            v[parts == 0] = v[parts == 0] + np.array([0.0, 0.0, s[0]])
        else:
            v[parts == 0] = v[parts == 0] @ R.from_rotvec((0, 0, -s[0])).as_matrix().T
        out[t] = v @ R.from_rotvec(s[1:4]).as_matrix().T + s[4:7]
    return out


class _PortablePickler(pickle.Pickler):
    '''Pickles numpy arrays as np.array(list, dtype) so numpy 1.x can load what numpy 2 wrote (np.save pickles
    arrays through numpy._core, which numpy 1.23 in bimart_env does not have). float32 round-trips exactly.'''

    def reducer_override(self, obj):
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                return np.array, ((obj.item() if obj.ndim == 0 else obj.tolist()), "O")
            return np.array, (obj.tolist(), obj.dtype.str)
        if isinstance(obj, np.generic):
            raise TypeError("numpy scalar %r in a pickled .npy: use a Python number" % obj)
        return NotImplemented


def save_dict_npy(path, d):
    '''np.save(path, d) as ARCTIC's *.mano.npy (a pickled 0-d object array), readable by numpy 1.x and 2.x.'''
    with open(path, "wb") as f:
        np.lib.format.write_array_header_1_0(f, {"descr": "|O", "fortran_order": False, "shape": ()})
        _PortablePickler(f, protocol=3).dump(np.array(d, dtype=object))


# ------------------------------------------------------------------- one clip
_MANO = {}


def mano_parts(side):
    '''(hands_mean, layer, model arrays) of one MANO hand.'''
    from hoi_gen.io.mano import load_mano, mano_layer
    if side not in _MANO:
        m = load_mano(side)
        _MANO[side] = (m["hands_mean"].astype(np.float64), mano_layer(side), m)
    return _MANO[side]


def rotate_mano(A, global_orient, transl, betas, model):
    '''MANO parameters of the same hand after the world rotation A (3x3, about the world origin).

    MANO turns the hand about its root joint J0 (fixed by the shape) and then adds transl: v = R (u - J0) + J0 + t.
    So A v = (A R) (u - J0) + J0 + (A (J0 + t) - J0), as in utils/mano_utils.transform_mano_parameters_tensordict.
    '''
    v_shaped = model["v_template"] + np.einsum("vck,k->vc", model["shapedirs"][:, :, :len(betas)], betas)
    j0 = np.asarray(model["J_regressor"])[0] @ v_shaped
    rot = R.from_matrix(A @ R.from_rotvec(global_orient).as_matrix()).as_rotvec()
    return rot, (j0 + transl) @ A.T - j0


def quick_usable(npz_path):
    '''Cheap pre-filter on qpos alone (no URDF): exactly one joint moves.'''
    z = np.load(npz_path, allow_pickle=True)
    q = z["object_qpos"].astype(np.float64)  # as export_clip, so both count the same joints
    if q.size == 0:
        return False
    return int(((q.max(0) - q.min(0)) > MOVE_TOL).sum()) == 1


def surface_points(meshes, seed):
    '''hu.SHAPE_POINTS area-weighted samples of the union of (verts, faces) meshes.'''
    tri = trimesh.util.concatenate([trimesh.Trimesh(v, f, process=False) for v, f in meshes])
    return np.asarray(trimesh.sample.sample_surface(tri, hu.SHAPE_POINTS, seed=seed)[0], np.float64)


_ARCTIC = {}


def arctic_shape(arctic_raw, cat):
    '''(moving, fixed) surface points of an ARCTIC object as stored: its original frame, closed (angle 0).'''
    if cat not in _ARCTIC:
        d = os.path.join(arctic_raw, "meta/object_vtemplates", cat)
        m = trimesh.load(os.path.join(d, "mesh.obj"), process=False, force="mesh")
        with open(os.path.join(d, "parts.json")) as f:
            part = np.array(json.load(f))[m.faces[:, 0]]
        v = np.asarray(m.vertices, np.float64)
        _ARCTIC[cat] = tuple(surface_points([(v, m.faces[part == k])], k) for k in (0, 1))
    return _ARCTIC[cat]


def match_turn(shape, ref, turns):
    '''The turn about z (degrees, out of `turns`) that lines `shape` up best with `ref` -> (turn, error). Both are
    (moving, fixed) points about the hinge; each is scaled to RMS radius 1. Error: the mean nearest-point distance
    both ways, moving part to moving part and fixed to fixed.'''
    from scipy.spatial import cKDTree
    scaled = [[p / np.sqrt((np.concatenate(s) ** 2).sum(1).mean()) for p in s] for s in (shape, ref)]
    trees = [cKDTree(p) for p in scaled[1]]
    best = (None, np.inf)
    for t in turns:
        Rz = R.from_euler("z", t, degrees=True).as_matrix()
        err = 0.0
        for p, r, tree in zip(scaled[0], scaled[1], trees):
            q = p @ Rz.T
            err += (tree.query(q)[0].mean() + cKDTree(q).query(r)[0].mean()) / 4
        if err < best[1]:
            best = (float(t), float(err))
    return best


def template_frame(rule, axis_base, R_WB0, q, joint, key, zero_q, world, motion="", shape=None, arctic_raw=None):
    '''Template axes for one clip -> (sigma, q_ref, z_base, x_base, info). The template z axis is -sigma * the joint
    axis (unit, base frame), BimArt's angle is sigma * (qpos - q_ref), and the template shows the object at q_ref.
    shape: (moving, fixed) surface points in the base frame about the hinge, the moving part at q[0].

    All rules but "urdf" share ARCTIC's hinge conventions (the same for its 11 objects):
      * vertical hinges (|cos(axis, up)| >= VERTICAL_COS): z points up (ARCTIC 3 of 3);
      * other hinges: z is signed so that a positive angle opens the part. Which way it opens comes from the shape
        (hoigen_utils.opening_sign: away from the fixed part, compared at the angles the clip visits, since some joint
        limits cannot be reached, e.g. a lid below the table). Parts without a closed side (wheels, knobs): z points
        to the person's right, which is also where it points for a lid opened by a person in front of it;
      * q_ref, where the angle is 0, is the joint limit on the closed side. Without a closed side: the limit that
        keeps the angle positive. Joints without limits, or with a full turn between them: the clip's extreme angle
        on the closed side, or its first one.
    The pose the clip starts in must not decide any of this. Until 2026-12-11 "closed" was the limit nearest the
    clip's start, so clips starting open got z reversed and, with up fixed, the object turned 180 deg: 131 of the 197
    laptops with a clear base side.
    They differ in the turn of the object about z:
      * "gravity" (default) fixes it from the world with the object at rest (the base pose at the clip's first frame),
        hoigen_utils.gravity_axes: horizontal hinges y = world up, vertical hinges x = toward the person. So "up" and
        "the person's side" are the same template directions for every object. arctic_frame.py re-frames ARCTIC with
        the same rule, so both datasets match.
      * "arctic_random" turns each object by a random angle (fixed per object). The models trained on it memorised
        each object at its one turn (2026-12-06: a new turn on training clips, 0.7 -> 6.6 cm with GT contact).
      * "arctic_original" goes with ARCTIC in its original frame. ARCTIC turns each of its 11 objects differently, so
        there is no rule to follow; a clip whose object type and moving part ARCTIC also has (hoigen_utils.
        arctic_counterpart, e.g. a laptop's screen) is lined up with that ARCTIC object's stored shape (match_turn).
        Horizontal hinges: up as at rest for ARCTIC's object, or the opposite way where that fits the shape better
        (ARCTIC's phone rests face down); vertical hinges: any turn. All other clips get arctic_random's turn.
    "urdf" is the earliest rule: z = -joint axis, x from the URDF base frame, q_ref = the joint's zero.
    '''
    a = axis_base / np.linalg.norm(axis_base)
    if rule == "urdf":
        z_b = -a
        e = np.eye(3)[0] if abs(z_b[0]) < 0.9 else np.eye(3)[1]
        x_b = e - e.dot(z_b) * z_b
        return 1.0, zero_q, z_b, x_b / np.linalg.norm(x_b), {"rule": "urdf"}
    up, toward = WORLD_UP[world], TOWARD_PERSON[world]
    a_w = R_WB0 @ a
    cos_up = float(a_w @ up)
    q_min, q_max = float(q.min()), float(q.max())
    limited = joint.lower is not None and joint.upper is not None and joint.upper - joint.lower < 2 * np.pi - 1e-3
    lo, hi = q_min - hu.OPEN_WIDEN, q_max + hu.OPEN_WIDEN
    if limited:
        lo, hi = max(lo, min(joint.lower, q_min)), min(hi, max(joint.upper, q_max))
    opens, margin = hu.opening_sign(shape[0], shape[1], a, lo - q[0], hi - q[0])
    if abs(cos_up) >= VERTICAL_COS:
        sigma, z_rule = (-1.0 if cos_up > 0 else 1.0), "vertical hinge: z up"
    elif opens:
        sigma, z_rule = opens, "positive angle opens (from the shape)"
    else:
        right = np.cross(up, toward)
        ref = right if abs(a_w @ right) >= 0.3 else toward
        sigma, z_rule = (-1.0 if a_w @ ref > 0 else 1.0), "no closed side: z to the person's right"
    if limited:
        closed = joint.lower if (opens or sigma) > 0 else joint.upper
    else:
        closed = q[0] if not opens else q_min if opens > 0 else q_max
    z_b = -sigma * a
    up_b, toward_b = R_WB0.T @ up, R_WB0.T @ toward   # world up / object -> person at rest, in the base frame
    info = {"rule": rule, "hinge": "vertical" if abs(cos_up) >= VERTICAL_COS else "horizontal",
            "hinge_up_cos": round(cos_up, 4), "z_rule": z_rule, "sigma": sigma, "closed_q": float(closed),
            "opens": opens, "open_margin": round(margin, 4)}
    cat = hu.arctic_counterpart(key, motion, joint.name) if rule == "arctic_original" else None
    if cat:
        with open(ARCTIC_FRAMES) as f:
            own = json.load(f)["objects"][cat]
        if own["hinge"] != info["hinge"]:
            cat = None
    if rule == "arctic_original":
        info["arctic_counterpart"] = cat
    if cat:
        x_g, y_g, z_g, _ = hu.gravity_axes(z_b, up_b, toward_b)
        RM_own = np.stack([x_g, y_g, z_g], 1) @ np.array(own["M"])   # v_gravity = M v_original
        sigma = sigma * own["sigma"]
        ref = arctic_shape(arctic_raw, cat)
        shape_at = lambda q_c: (shape[0] @ hu.axis_rotation(a, q_c - q[0]).T @ RM_own, shape[1] @ RM_own)
        if info["hinge"] == "horizontal":
            turn, err = match_turn(shape_at(closed), ref, (0, 180))
        else:
            # z is up whichever way the part opens, so the closed limit can be read off ARCTIC's closed shape as well:
            # some microwave doors swing into the cavity by their URDF, and there the parts are closest
            found = []
            for q_c in ((joint.lower, joint.upper) if limited else (closed,)):
                turn, _ = match_turn(shape_at(q_c), ref, range(0, 360, 5))
                turn, err = match_turn(shape_at(q_c), ref, np.arange(turn - 4, turn + 5))
                found.append((err, turn, q_c))
            err, turn, closed = min(found)
            info["closed_q"] = float(closed)
        RM_own = RM_own @ R.from_euler("z", -turn, degrees=True).as_matrix()   # v_new = Rz(turn) v
        x_b, z_b = RM_own[:, 0], RM_own[:, 2]
        info.update(sigma=sigma, turn_rule="shape lined up with ARCTIC's %s" % cat, match_turn_deg=turn % 360,
                    match_error=round(err, 4))
    elif rule == "gravity":
        x_b, _, _, hinge = hu.gravity_axes(z_b, up_b, toward_b)
        assert hinge == info["hinge"]
        info["turn_rule"] = "x = toward the person at rest" if hinge == "vertical" else "y = world up at rest"
    else:
        e = np.eye(3)[0] if abs(z_b[0]) < 0.9 else np.eye(3)[1]
        e1 = e - e.dot(z_b) * z_b
        e1 /= np.linalg.norm(e1)
        turn = float(np.random.default_rng(zlib.crc32(("turn:" + key).encode())).uniform(0, 2 * np.pi))
        x_b = np.cos(turn) * e1 + np.sin(turn) * np.cross(z_b, e1)
        info["turn_deg"] = round(np.degrees(turn), 2)
    RM = np.stack([x_b, np.cross(z_b, x_b), z_b], 1)   # columns: template axes in the base frame
    info["up_template"] = np.round(RM.T @ up_b, 4).tolist()          # world up at rest, template coordinates
    info["toward_template"] = np.round(RM.T @ toward_b, 4).tolist()  # object -> person at rest, template coordinates
    return sigma, float(closed), z_b, x_b, info


def slider_frame(rule, axis_base, R_WB0, q, joint, key, zero_q, world, shape):
    '''Template axes for a slider clip -> (sigma, q_ref, z_base, x_base, info), as template_frame for hinges: the
    template z axis is sigma * the joint axis (unit, base frame), state[0] = sigma * (qpos - q_ref) is the displacement
    in metres along it (the top part moves by state[0] * z), and the template shows the object at q_ref.
    shape: (moving, fixed) surface points in the base frame, the moving part at q[0]. The conventions are the hinges':
      * vertical slides (|cos(axis, up)| >= VERTICAL_COS): z points up, so the object stands upright in its template
        frame, like vertical hinges; a part that opens downwards (a toaster lever) then has state[0] <= 0;
      * other slides: z points the way the part opens (hoigen_utils.slide_opening_sign: away from the fixed part,
        compared at the positions the clip visits, widened by SLIDE_WIDEN within the joint limits), so state[0] >= 0.
        Parts without a closed side (a zipper's slider): z to the person's right, else toward the person;
      * q_ref, where state[0] is 0: the joint limit on the closed side (no closed side: the limit that keeps
        state[0] >= 0; no limits: the clip's extreme position on that side). Not the pose the clip starts in. Some
        URDF limits reach past where the part can be (a caliper's jaw 40 cm off its beam): when the limit is less
        closed (by more than OPEN_TOL) than some position between it and the clip's closed-side extreme, q_ref is
        the most closed of SLIDE_REF_STEPS such positions instead;
      * the turn about z as for hinges: "gravity" hoigen_utils.gravity_axes (horizontal slides y = world up,
        vertical slides x = toward the person, at rest); "arctic_random" and "arctic_original" the random turn per
        object (ARCTIC has no slider to line up with); "urdf": z = the joint axis, x from the base frame, q_ref = the
        joint's zero.'''
    a = axis_base / np.linalg.norm(axis_base)
    if rule == "urdf":
        e = np.eye(3)[0] if abs(a[0]) < 0.9 else np.eye(3)[1]
        x_b = e - e.dot(a) * a
        return 1.0, zero_q, a, x_b / np.linalg.norm(x_b), {"rule": "urdf", "joint_type": "prismatic"}
    up, toward = WORLD_UP[world], TOWARD_PERSON[world]
    a_w = R_WB0 @ a
    cos_up = float(a_w @ up)
    q_min, q_max = float(q.min()), float(q.max())
    limited = joint.lower is not None and joint.upper is not None and joint.upper > joint.lower
    lo, hi = q_min - hu.SLIDE_WIDEN, q_max + hu.SLIDE_WIDEN
    if limited:
        lo, hi = max(lo, min(joint.lower, q_min)), min(hi, max(joint.upper, q_max))
    opens, margin = hu.slide_opening_sign(shape[0], shape[1], a, lo - q[0], hi - q[0])
    vertical = abs(cos_up) >= VERTICAL_COS
    if vertical:
        sigma, z_rule = (1.0 if cos_up > 0 else -1.0), "vertical slide: z up"
    elif opens:
        sigma, z_rule = opens, "positive displacement opens (from the shape)"
    else:
        right = np.cross(up, toward)
        ref, z_rule = (right, "no closed side: z to the person's right") if abs(a_w @ right) >= 0.3 else \
            (toward, "no closed side: z toward the person")
        sigma = 1.0 if a_w @ ref > 0 else -1.0
    side = opens or sigma   # +1: the closed side is at low qpos
    if limited:
        closed = joint.lower if side > 0 else joint.upper
    else:
        closed = q_min if side > 0 else q_max
    limit = float(closed)
    grid = np.linspace(closed, q_min if side > 0 else q_max, hu.SLIDE_REF_STEPS)
    c = hu.slide_closeness(shape[0], shape[1], a, grid - q[0])
    best = int(np.argmax(c))
    closed_rule = "joint limit on the closed side" if limited else "the clip's extreme on the closed side"
    if c[best] > c[0] * (1 + hu.OPEN_TOL):
        closed = float(grid[best])
        closed_rule = "most closed position between the limit and the clip (the limit is %.0f%% less closed)" \
            % (100 * (1 - c[0] / c[best]))
    z_b = sigma * a
    up_b, toward_b = R_WB0.T @ up, R_WB0.T @ toward   # world up / object -> person at rest, in the base frame
    info = {"rule": rule, "joint_type": "prismatic", "slide": "vertical" if vertical else "horizontal",
            "slide_up_cos": round(cos_up, 4), "z_rule": z_rule, "sigma": sigma, "closed_q": float(closed),
            "closed_rule": closed_rule, "closed_limit": limit, "opens": opens, "open_margin": round(margin, 4)}
    if rule == "gravity":
        x_b, _, _, kind = hu.gravity_axes(z_b, up_b, toward_b)
        assert kind == info["slide"]
        info["turn_rule"] = "x = toward the person at rest" if vertical else "y = world up at rest"
    else:   # arctic_random, arctic_original: template_frame's random turn
        e = np.eye(3)[0] if abs(z_b[0]) < 0.9 else np.eye(3)[1]
        e1 = e - e.dot(z_b) * z_b
        e1 /= np.linalg.norm(e1)
        turn = float(np.random.default_rng(zlib.crc32(("turn:" + key).encode())).uniform(0, 2 * np.pi))
        x_b = np.cos(turn) * e1 + np.sin(turn) * np.cross(z_b, e1)
        info["turn_deg"] = round(np.degrees(turn), 2)
        if rule == "arctic_original":
            info["arctic_counterpart"] = None
    RM = np.stack([x_b, np.cross(z_b, x_b), z_b], 1)
    info["up_template"] = np.round(RM.T @ up_b, 4).tolist()
    info["toward_template"] = np.round(RM.T @ toward_b, 4).tolist()
    return sigma, float(closed), z_b, x_b, info


JOINT_TYPES = {"hinge": ("revolute", "continuous"), "prismatic": ("prismatic",)}


def export_clip(npz_path, out_dir, num_points, margin, force, world="arctic", frame_rule="gravity",
                arctic_raw="data/arctic_raw", joint_kind="hinge"):
    from hoi_gen.assets.urdf import load_object
    from hoi_gen.io.mano import mano_forward

    folder = os.path.basename(os.path.dirname(npz_path))
    motion = hu.motion_name(os.path.basename(npz_path)[:-len("_mano.npz")])
    source = folder.split("__")[0]
    key = hu.object_key(folder)
    seq = "%s_%s" % (key, motion)
    row = {"folder": folder, "key": key, "seq": seq, "subject": source, "source_npz": npz_path, "world": world}

    def skip(reason):
        row["skip"] = reason
        return row

    seq_dir = os.path.join(out_dir, "raw_seqs", source)
    tmpl_dir = os.path.join(out_dir, "meta", "object_vtemplates", key)
    done = os.path.join(tmpl_dir, "info.json")
    if os.path.exists(done) and not force:
        with open(done) as f:
            old = json.load(f)["clip"]
        made_by = old.get("template_frame", {})  # "opens": exported since the 2026-12-11 fix of the opening direction
        if made_by.get("rule") == frame_rule and (frame_rule == "urdf" or "opens" in made_by) \
                and old.get("joint_type") in JOINT_TYPES[joint_kind]:
            return old

    z = np.load(npz_path, allow_pickle=True)
    qpos = z["object_qpos"].astype(np.float64)
    names = [str(n) for n in z["object_joint_names"]]
    moving = np.where((qpos.max(0) - qpos.min(0)) > MOVE_TOL)[0] if qpos.size else []
    if len(moving) != 1:
        return skip("%d moving joints" % len(moving))
    ji = int(moving[0])
    obj = load_object(str(z["object_urdf"]))
    if obj.joint_names != names:
        return skip("joint names differ from the URDF")
    joint = obj.joint(names[ji])
    row.update(joint=joint.name, joint_type=joint.type)
    if joint.type not in JOINT_TYPES[joint_kind]:
        return skip("the moving joint is %s" % joint.type)
    slider = joint.type == "prismatic"
    move4 = trans4 if slider else rot4   # the child's motion about / along its joint axis by qpos

    hand_state = np.asarray(z["hand_state"])
    crop = hu.crop_range(hand_state, margin)
    if crop is None:
        return skip("no hand is ever attached")
    lo, hi = crop
    hs = hand_state[lo:hi + 1].astype(np.int8)
    if not hu.window_starts(hs):
        return skip("no window with a hand attached in at least half of its frames")

    # world poses in the output world frame (A4), and link poses in the base (root link) frame
    A4 = np.eye(4)
    A4[:3, :3] = WORLDS[world]
    base = A4 @ z["object_base_pose"].astype(np.float64)
    links = [str(n) for n in z["object_link_names"]]
    LP = A4 @ z["object_link_poses"].astype(np.float64)
    inv_base = np.linalg.inv(base)
    P = {ln: inv_base @ LP[:, i] for i, ln in enumerate(links)}
    if obj.root not in P or np.abs(P[obj.root] - np.eye(4)).max() > RIGID_TOL:
        return skip("root link pose differs from object_base_pose")
    child = joint.child
    moving_links = set(obj.descendants(child))
    axis = joint.axis / np.linalg.norm(joint.axis)
    q = qpos[:, ji]
    PC = P[child]
    rigid_err = np.abs(PC[0] @ move4(axis, q - q[0]) - PC).max()  # the child turns about / slides along its axis
    for ln in obj.link_meshes:
        if ln not in P:
            return skip("link %s has no stored pose" % ln)
        rel = np.linalg.inv(PC) @ P[ln] if ln in moving_links else P[ln]
        rigid_err = max(rigid_err, np.abs(rel - rel[0]).max())
    row["rigid_err"] = float(rigid_err)
    if rigid_err > RIGID_TOL:
        return skip("links do not move as one %s (err %.2e)" % ("slider" if slider else "hinge", rigid_err))
    if slider:
        travel = hu.test_window_travel(q[lo:hi + 1], hs)
        row.update(travel_m=float(np.ptp(q)), test_window_travel_m=[round(t, 5) for _, t in travel])
        if np.ptp(q) < hu.SLIDE_MIN_TRAVEL:
            return skip("the slider travels under %g m (a press)" % hu.SLIDE_MIN_TRAVEL)
        if max(t for _, t in travel) < hu.SLIDE_MIN_WINDOW_TRAVEL:
            return skip("no test window moves the slider %g m" % hu.SLIDE_MIN_WINDOW_TRAVEL)

    # template frame: origin on the hinge, z along it (BimArt turns the top part by R_z(-angle) about it); sliders:
    # origin at the joint's frame with the slider closed (moved there below), z along the slide
    p = PC[0][:3, 3].copy()
    meshes = {0: [], 1: []}  # the surface of the moving (0) and the fixed part (1), base frame about the hinge, at q[0]
    for ln, mesh in obj.link_meshes.items():
        meshes[0 if ln in moving_links else 1].append((transform(P[ln][0], np.asarray(mesh.vertices, np.float64)) - p,
                                                       np.asarray(mesh.faces, np.int64)))
    if not meshes[0] or not meshes[1]:
        return skip("the %s part has no surface" % ("moving" if not meshes[0] else "static"))
    shape = [surface_points(meshes[k], k) for k in (0, 1)]
    if slider:
        sigma, q_ref, z_ax, x_ax, frame = slider_frame(frame_rule, PC[0][:3, :3] @ axis, base[0][:3, :3], q, joint,
                                                       key, float(obj.zero_qpos()[ji]), world, shape)
        p = p + (q_ref - q[0]) * (PC[0][:3, :3] @ axis)
    else:
        sigma, q_ref, z_ax, x_ax, frame = template_frame(frame_rule, PC[0][:3, :3] @ axis, base[0][:3, :3], q, joint,
                                                         key, float(obj.zero_qpos()[ji]), world, motion, shape,
                                                         arctic_raw)
    RM = np.stack([x_ax, np.cross(z_ax, x_ax), z_ax], 1)  # columns: template axes in the base frame
    PC_ref = PC[0] @ move4(axis, np.array([q_ref - q[0]]))[0]
    row["template_frame"] = frame

    verts, faces, parts, nv = [], [], [], 0
    for ln, mesh in obj.link_meshes.items():
        T_l = PC_ref @ np.linalg.inv(PC[0]) @ P[ln][0] if ln in moving_links else P[ln][0]
        v = (transform(T_l, np.asarray(mesh.vertices, np.float64)) - p) @ RM
        verts.append(v)
        faces.append(np.asarray(mesh.faces, np.int64) + nv)
        parts.append(np.full(len(v), 0 if ln in moving_links else 1, np.int64))
        nv += len(v)
    if not verts:
        return skip("no geometry")
    mverts, mfaces, mparts = np.concatenate(verts), np.concatenate(faces), np.concatenate(parts)
    tri = trimesh.Trimesh(mverts, mfaces, process=False)
    face_part = mparts[mfaces[:, 0]]
    areas = np.array([tri.area_faces[face_part == k].sum() for k in (0, 1)])
    row["part_area_m2"] = areas.round(6).tolist()
    if (areas <= 0).any():
        return skip("the %s part has no surface" % ("moving" if areas[0] <= 0 else "static"))

    # the template: surface samples (at least MIN_PART per part) and a mesh on them, part by part
    n0 = int(np.clip(round(num_points * areas[0] / areas.sum()), MIN_PART, num_points - MIN_PART))
    seed = zlib.crc32(key.encode())
    samples, sparts, sfaces, quality, offset = [], [], [], [], 0
    for k, n in ((0, n0), (1, num_points - n0)):
        sel = face_part == k
        used = np.unique(mfaces[sel])
        remap = np.full(len(mverts), -1, np.int64)
        remap[used] = np.arange(len(used))
        pts, fcs, q_info = sample_mesh(mverts[used], remap[mfaces[sel]], n, seed + k)
        samples.append(pts)
        sfaces.append(fcs + offset)
        sparts.append(np.full(n, k, np.int64))
        quality.append(q_info)
        offset += n
    tverts, tfaces, tparts = np.concatenate(samples), np.concatenate(sfaces), np.concatenate(sparts)
    N = num_points
    row["template_mesh"] = {k: [qi[k] for qi in quality] for k in quality[0]}

    # object state per frame: [angle, rotvec, translation in mm]
    RWB, tWB = base[:, :3, :3], base[:, :3, 3]
    Rg = RWB @ RM
    tg = RWB @ p + tWB
    angle = sigma * (q - q_ref)   # template z = -sigma * joint axis, so R_z(-angle) is the joint's turn by q - q_ref
    # (sliders: template z = sigma * joint axis, so angle * z is the joint's displacement by q - q_ref, in metres)
    state = np.concatenate([angle[:, None], R.from_matrix(Rg).as_rotvec(), tg * 1000.0], 1).astype(np.float32)

    # check: BimArt's posing of the template from the float32 state (as BimArt reads it) vs the link poses
    st = state[lo:hi + 1].copy()
    st[:, 4:] /= 1000
    pts_B_ref = tverts[:N] @ RM.T + p  # template points at q_ref, base frame
    mov = tparts[:N] == 0
    direct = np.empty((hi - lo + 1, N, 3))
    for i, t in enumerate(range(lo, hi + 1)):
        pB = pts_B_ref.copy()
        pB[mov] = transform(PC[t] @ np.linalg.inv(PC_ref), pB[mov])
        direct[i] = transform(base[t], pB)
    pose_err = float(np.abs(bimart_pose(tverts[:N], tparts[:N], st.astype(np.float64), slider) - direct).max())
    row["pose_err_m"] = pose_err
    if pose_err > POSE_TOL:
        return skip("template + state do not reproduce the object (err %.2e m)" % pose_err)

    # hands: ARCTIC's mano dict (relative hand pose), cropped
    check_frames = np.array([0, (hi - lo) // 2, hi - lo])
    mano, ref_hands = {}, {}
    for side in ("left", "right"):
        hands_mean, layer, model = mano_parts(side)
        go = z[side + "_global_orient"].astype(np.float64)
        hp = z[side + "_hand_pose"].astype(np.float64)
        tr = z[side + "_transl"].astype(np.float64)
        betas = z[side + "_betas"].astype(np.float64)
        fit = z[side + "_fit_mm"].astype(np.float64)
        go_w, tr_w = rotate_mano(A4[:3, :3], go, tr, betas, model)
        sl = slice(lo, hi + 1)
        mano[side] = {"rot": go_w[sl].astype(np.float32), "pose": (hp - hands_mean)[sl].astype(np.float32),
                      "trans": tr_w[sl].astype(np.float32), "shape": betas.astype(np.float32),
                      "fitting_err": fit[sl, 0] / 1000.0}  # hoi_gen's SMPL-X -> MANO paired-vertex mean, m
        f = check_frames + lo
        # reference: hoi_gen's own hand, rotated as a point set (features.py compares BimArt's layer against it)
        ref_hands[side] = mano_forward(layer, go[f], hp[f], tr[f], betas).vertices.detach().numpy() @ A4[:3, :3].T

    os.makedirs(seq_dir, exist_ok=True)
    os.makedirs(tmpl_dir, exist_ok=True)
    stem = os.path.join(seq_dir, seq)
    np.save(stem + ".object.npy", state[lo:hi + 1])
    save_dict_npy(stem + ".mano.npy", mano)
    np.save(stem + ".hand_state.npy", hs)
    np.savez(stem + ".check.npz", frames=check_frames, obj_points_world=direct[check_frames],
             left_verts=ref_hands["left"], right_verts=ref_hands["right"])
    extra = {"joint_type": np.array("prismatic")} if slider else {}  # hinge templates have none (as before)
    np.savez(os.path.join(tmpl_dir, "template.npz"), verts=tverts, faces=tfaces, parts=tparts,
             num_feature_verts=np.int64(N), mesh_verts=mverts, mesh_faces=mfaces, mesh_parts=mparts, **extra)
    train_windows = hu.window_starts(hs)
    row.update(
        T=int(len(hand_state)), frame_lo=lo, frame_hi=hi, saved_frames=int(hi - lo + 1),
        first_hold=int(np.where(hu.held_mask(hand_state))[0][0]), last_hold=int(np.where(hu.held_mask(hand_state))[0][-1]),
        train_windows=len(train_windows), test_windows=len(hu.non_overlapping(train_windows)),
        num_feature_verts=N, part_points=[n0, N - n0], mesh_verts=int(len(mverts)), mesh_faces=int(len(mfaces)),
        q_ref=q_ref, **{"displacement_range_m" if slider else "angle_range": [float(angle.min()), float(angle.max())]})
    info = {"clip": row, "urdf": str(z["object_urdf"]),
            "world": {"arctic": "ARCTIC's: z up, person facing -y (hoi_gen's world turned +90 deg about x)",
                      "hoigen": "hoi_gen's: y up, person facing +z"}[world],
            "hinge_point_base": p.tolist(),
            "template_axes_base": RM.tolist(), "joint_axis_child": axis.tolist(),
            "geometry": "hoi_gen.assets.urdf.load_object (collision meshes, else visual)",
            "template": "verts = N surface samples (part 0 then part 1), faces = a mesh on them (export.sample_mesh); "
                        "mesh_* = the original geometry in the template frame; part 0 = moving (top), "
                        "1 = static (bottom); metres"
                        + ("; part 0 slides along z by state[0] (metres, 0 = closed)" if slider else "")}
    with open(done, "w") as f:
        json.dump(info, f, indent=1)
    return row


def job(a):
    t0 = time.time()
    try:
        row = export_clip(*a)
    except Exception as e:  # keep going; the row says why
        row = {"source_npz": a[0], "skip": "error: %r" % e, "traceback": traceback.format_exc()}
    row["seconds"] = round(time.time() - t0, 1)
    return row


def init_worker():
    import torch
    torch.set_num_threads(1)


def main():
    args = parse_args()
    files = sorted(glob.glob(os.path.join(args.mano_dir, "*", "*_mano.npz")))
    if args.only:
        files = [f for f in files if os.path.basename(os.path.dirname(f)) in set(args.only)]
    keys = [hu.object_key(os.path.basename(os.path.dirname(f))) for f in files]
    assert len(set(keys)) == len(keys), "object keys collide"
    with Pool(args.workers) as pool:
        ok = pool.map(quick_usable, files, chunksize=16)
    cand = [f for f, k in zip(files, ok) if k]
    print("%d motions, %d with exactly one moving joint" % (len(files), len(cand)), flush=True)
    if args.limit:
        cand = cand[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    rows = []
    with Pool(args.workers, initializer=init_worker) as pool:
        for i, row in enumerate(pool.imap_unordered(job, [(f, args.out, args.num_points, args.margin, args.force, args.world,
                                                           args.template_frame, args.arctic_raw, args.joint_type)
                                                         for f in cand])):
            rows.append(row)
            if (i + 1) % 50 == 0 or i + 1 == len(cand):
                print("%d / %d (%d exported)" % (i + 1, len(cand), sum("skip" not in r for r in rows)), flush=True)
    rows.sort(key=lambda r: r.get("source_npz", ""))
    kept = [r for r in rows if "skip" not in r]
    with open(os.path.join(args.out, "clips.jsonl"), "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out, "skipped.jsonl"), "w") as f:
        for r in rows:
            if "skip" in r:
                f.write(json.dumps(r) + "\n")
    reasons = {}
    for r in rows:
        if "skip" in r:
            k = r["skip"].split(" (err")[0] if not r["skip"].startswith("error") else "error"
            reasons[k] = reasons.get(k, 0) + 1
    print("exported %d clips; skipped %d: %s" % (len(kept), len(rows) - len(kept), reasons))
    if kept:
        print("pose err max %.2e m, rigid err max %.2e" % (max(r["pose_err_m"] for r in kept),
                                                          max(r["rigid_err"] for r in kept)))


if __name__ == "__main__":
    main()
