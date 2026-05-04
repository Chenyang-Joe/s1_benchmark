"""Mesh-sequence -> animated GLB writer.

Given (initial_mesh, rigging, fitted_sequence, [joints_seq]), write a single
animated GLB that plays the vertex deformation (and optionally a skeleton
overlay) through time. Uses glTF 2.0 morph targets (frame 0 as base +
per-frame displacements + STEP-interpolated keyframe animation over the morph
weights) for EVERY piece of geometry — so joints and bones move in lock-step
with the mesh.

When `joints_seq` is provided, the GLB mesh node gets two additional
primitives: small axis-aligned cubes at each joint, plus LINES between each
parent-child joint pair. All share one vertex buffer and one morph-target
animation.

Skeleton placement: the raw `rig.joints` positions produced by learned rigs
(like DT4D's) often do NOT sit at anatomically intuitive locations — some
joints have zero skinning weight (pure pivots) and can fall outside the mesh
bbox, and active joints can drift tens of percent of the mesh diagonal from
where the mesh actually is. To make the overlay hug the mesh, we compute
weight-weighted anatomical anchors per frame:
    anchor[t, j] = sum_i( W[i, j] * mesh[t, i] ) / sum_i( W[i, j] )
and use those as the visualized joint positions. Passive joints (zero weight
denominator) fall back to the FK-posed `joints_seq[t, j]`.

*ported from CANOR_GAUSS/src/stage1/utils.py:viz_mesh_seq (GLB packer / morph-
 target layout). The skeleton-overlay machinery is local to this file.
*referenced per user: CANOR_GAUSS/src/stage2/viz_utils.py (same GLB pattern)
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .dataset import Rigging


# Unit cube, 8 corners of [-1, 1]^3.
_CUBE_CORNERS = np.array([
    [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1],
    [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1],
], dtype=np.float32)

# 12 triangles (indices into the 8 corners above). Consistent outward winding.
_CUBE_TRIS = np.array([
    [0, 2, 1], [0, 3, 2],   # -z
    [4, 5, 6], [4, 6, 7],   # +z
    [0, 1, 5], [0, 5, 4],   # -y
    [2, 3, 7], [2, 7, 6],   # +y
    [1, 2, 6], [1, 6, 5],   # +x
    [0, 4, 7], [0, 7, 3],   # -x
], dtype=np.int32)


# Unit icosahedron: 12 vertices on the unit sphere (φ = golden ratio).
# Compact + roughly spherical — good for drawing ellipsoid markers (one per GB).
_PHI = (1.0 + np.sqrt(5.0)) / 2.0
_ICO_VERTS = (np.array([
    [ 0,  1,  _PHI], [ 0,  1, -_PHI], [ 0, -1,  _PHI], [ 0, -1, -_PHI],
    [ 1,  _PHI,  0], [ 1, -_PHI,  0], [-1,  _PHI,  0], [-1, -_PHI,  0],
    [ _PHI,  0,  1], [-_PHI,  0,  1], [ _PHI,  0, -1], [-_PHI,  0, -1],
], dtype=np.float32))
_ICO_VERTS = _ICO_VERTS / np.linalg.norm(_ICO_VERTS, axis=-1, keepdims=True)

# 20 triangles with outward-facing winding (standard icosahedron topology).
_ICO_TRIS = np.array([
    [ 0,  2,  8], [ 0,  8,  4], [ 0,  4,  6], [ 0,  6,  9], [ 0,  9,  2],
    [ 3, 10,  1], [ 3,  5, 10], [ 3,  7,  5], [ 3, 11,  7], [ 3,  1, 11],
    [ 2,  5,  8], [ 8,  5, 10], [ 8, 10,  4], [ 4, 10,  1], [ 4,  1,  6],
    [ 6,  1, 11], [ 6, 11,  9], [ 9, 11,  7], [ 9,  7,  2], [ 2,  7,  5],
], dtype=np.int32)


def _quat_to_mat_np(q: np.ndarray) -> np.ndarray:
    """(..., 4) unit quaternion (w, x, y, z) -> (..., 3, 3) rotation matrix.
    Pure numpy (no torch); same math as the torch version in gb_optimizer.
    """
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    two_s = 2.0 / (q * q).sum(-1)
    out = np.stack([
        1 - two_s * (y * y + z * z),
        two_s * (x * y - z * w),
        two_s * (x * z + y * w),
        two_s * (x * y + z * w),
        1 - two_s * (x * x + z * z),
        two_s * (y * z - x * w),
        two_s * (x * z - y * w),
        two_s * (y * z + x * w),
        1 - two_s * (x * x + y * y),
    ], axis=-1)
    return out.reshape(q.shape[:-1] + (3, 3))


def _build_ellipsoid_verts(
    center:      np.ndarray,   # (T, S, 3)
    scaling:     np.ndarray,   # (T, S, 3)
    orientation: np.ndarray,   # (T, S, 4)
) -> np.ndarray:
    """Build (T, S, K, 3) ellipsoid vertex array from per-frame GB params.

    For each (frame t, GB s):
      ellipsoid_vert[t, s, k] = R(q[t, s]) @ (unit_sphere[k] * scaling[t, s])
                                + center[t, s]
    where unit_sphere is `_ICO_VERTS` (K=12). The ellipsoid is axis-aligned in
    the GB's local frame (per-axis σ), then rotated into world frame.
    """
    T, S, _ = center.shape
    K = _ICO_VERTS.shape[0]
    R = _quat_to_mat_np(orientation.reshape(-1, 4)).reshape(T, S, 3, 3)        # (T, S, 3, 3)
    scaled = _ICO_VERTS[None, None, :, :] * scaling[:, :, None, :]             # (T, S, K, 3)
    rotated = np.einsum('tsij,tskj->tski', R, scaled)                          # (T, S, K, 3)
    return rotated + center[:, :, None, :]


def _weight_weighted_anchors(
    seq_verts: np.ndarray,   # (T, V, 3) float32
    W:         np.ndarray,   # (V, J)    float32
    fallback:  np.ndarray,   # (T, J, 3) float32 — used for passive joints
) -> np.ndarray:
    """Anatomical anchor per (frame, joint) = weight-weighted vertex centroid.

        anchor[t, j] = sum_i( W[i, j] * seq_verts[t, i] )  /  sum_i( W[i, j] )

    Joints with zero total weight (passive pivots) have an undefined centroid;
    those entries are filled from `fallback` (typically the FK-posed stored
    joint positions from the optimizer). Returns (T, J, 3) float32.
    """
    W_sum = W.sum(axis=0)                          # (J,)
    active = W_sum > 0.0                           # (J,) bool
    weighted = np.einsum('vj,tvd->tjd', W, seq_verts)  # (T, J, 3)

    anchor = np.empty_like(weighted)
    anchor[:, active, :]  = weighted[:, active, :] / W_sum[active][None, :, None]
    anchor[:, ~active, :] = fallback[:, ~active, :]
    return anchor.astype(np.float32)


def write_glb(
    mesh_init:      np.ndarray,             # (V, 3)    float32 — base / rest pose
    rigging:        Rigging | None,         # used only for parents when joints_seq given; can be None for GB mode
    seq_fitted:     np.ndarray,             # (T, V, 3) float32 — fitted vertex sequence
    faces:          np.ndarray,             # (F, 3)    int32   — shared triangle indices
    save_path:      str | Path,
    fps:            float                = 30.0,
    joints_seq:     np.ndarray | None    = None,   # (T, J, 3) — posed joints per frame (skeleton mode)
    skeleton_scale: float                = 0.015,  # joint-marker edge as fraction of mesh bbox diag
    gb_seq:         dict | None          = None,   # {'center': (T,S,3), 'scaling': (T,S,3), 'orientation': (T,S,4)}
) -> None:
    """Write `seq_fitted` as an animated GLB; optionally overlay a skeleton OR GB rig.

    Mesh layout:
      - base positions: mesh_init
      - (T-1) morph targets, each = seq_fitted[t] - mesh_init
      - STEP-interpolated animation on morph weights at t/fps seconds

    Skeleton overlay (when joints_seq is not None):
      - joint markers: J small axis-aligned cubes (prim 1, TRIANGLES)
      - bones:         one LINES primitive (prim 2, mode=1) between each
                       parent-child joint pair
      - all skeleton geometry shares the mesh's POSITION accessor + morph
        targets, so it animates in sync with the mesh

    GB overlay (when gb_seq is not None):
      - S ellipsoids, each = icosahedron transformed by (scale, rotate, translate)
        per GB per frame (prim 1, TRIANGLES, cyan material)
      - same morph-target pattern: base = frame-0 ellipsoids, morph delta =
        posed_ellipsoids[t] − base, animation uses the shared weights.

    `joints_seq` and `gb_seq` are mutually exclusive.
    """
    if joints_seq is not None and gb_seq is not None:
        raise ValueError("joints_seq and gb_seq are mutually exclusive")
    T, V, _ = seq_fitted.shape
    base_verts = np.ascontiguousarray(mesh_init, dtype=np.float32)
    faces_np   = np.ascontiguousarray(faces,     dtype=np.int32)
    assert base_verts.shape == (V, 3), \
        f'mesh_init {base_verts.shape} and seq_fitted {seq_fitted.shape} disagree on V'

    # -------------------------------------------------------- skeleton / GB geometry
    has_skel = joints_seq is not None
    has_gb   = gb_seq is not None
    if has_gb:
        # per-frame ellipsoid vertices (T, S, K, 3)
        ell_T, S, _ = gb_seq['center'].shape
        assert ell_T == T, f'gb_seq T ({ell_T}) != seq_fitted T ({T})'
        K = _ICO_VERTS.shape[0]
        ell_verts = _build_ellipsoid_verts(
            gb_seq['center'].astype(np.float32),
            gb_seq['scaling'].astype(np.float32),
            gb_seq['orientation'].astype(np.float32),
        )                                                    # (T, S, K, 3)

        # base = frame 0 ellipsoid verts, flattened to (S*K, 3)
        gb_base = ell_verts[0].reshape(S * K, 3).astype(np.float32)

        all_base = np.concatenate([base_verts, gb_base], axis=0)
        V_all = V + S * K

        # per-frame morph deltas for mesh + ellipsoids
        def _morph(t: int) -> np.ndarray:
            mesh_d = (seq_fitted[t] - mesh_init).astype(np.float32)
            ell_d  = (ell_verts[t] - ell_verts[0]).reshape(S * K, 3).astype(np.float32)
            return np.concatenate([mesh_d, ell_d], axis=0)

    elif has_skel:
        assert joints_seq.shape[0] == T, \
            f'joints_seq T ({joints_seq.shape[0]}) != seq_fitted T ({T})'
        J = joints_seq.shape[1]
        parents = rigging.parents
        bones = [(p, c) for c, p in enumerate(parents) if p is not None]
        B = len(bones)

        # Replace raw rig-stored joint positions with weight-weighted anatomical
        # anchors derived from the actual mesh. This makes the skeleton hug the
        # mesh even for rigs whose stored joint positions drift from anatomy
        # (learned/optimized rigs like DT4D). Passive joints (zero skinning
        # weight) keep their FK-posed stored positions as a fallback.
        skel_pos = _weight_weighted_anchors(
            seq_fitted, rigging.weights, joints_seq,
        )                                                            # (T, J, 3)

        # marker cube size: small fraction of mesh bbox diagonal
        bbox_diag = float(np.linalg.norm(base_verts.max(0) - base_verts.min(0)))
        half_edge = skeleton_scale * bbox_diag

        # joint cube base positions at frame 0 (at anatomical anchors)
        cube_template = (half_edge * _CUBE_CORNERS)                     # (8, 3)
        cube_base = (skel_pos[0][:, None, :] + cube_template[None, :, :])
        cube_base = cube_base.reshape(J * 8, 3).astype(np.float32)      # (J*8, 3)

        # bone endpoint base positions at frame 0
        bone_base = np.zeros((2 * B, 3), dtype=np.float32)
        for i, (p, c) in enumerate(bones):
            bone_base[2 * i    ] = skel_pos[0, p]
            bone_base[2 * i + 1] = skel_pos[0, c]

        all_base = np.concatenate([base_verts, cube_base, bone_base], axis=0)
        V_all = V + J * 8 + 2 * B

        # per-frame morph deltas for mesh + cubes + bones
        def _morph(t: int) -> np.ndarray:
            mesh_d = (seq_fitted[t] - mesh_init).astype(np.float32)
            jdelta = (skel_pos[t] - skel_pos[0]).astype(np.float32)
            cube_d = np.repeat(jdelta, 8, axis=0)                       # (J*8, 3)
            bone_d = np.zeros((2 * B, 3), dtype=np.float32)
            for i, (p, c) in enumerate(bones):
                bone_d[2 * i    ] = jdelta[p]
                bone_d[2 * i + 1] = jdelta[c]
            return np.concatenate([mesh_d, cube_d, bone_d], axis=0)
    else:
        all_base = base_verts
        V_all    = V
        def _morph(t: int) -> np.ndarray:
            return (seq_fitted[t] - mesh_init).astype(np.float32)

    # ------------------------------------------------------------------ GLB buffer
    buf: bytearray = bytearray()
    accessors:    list[dict] = []
    buffer_views: list[dict] = []

    def _add(data: np.ndarray, comp_type: int, acc_type: str,
             target: int | None = None) -> int:
        data = np.ascontiguousarray(data)
        raw  = data.tobytes()
        offset = len(buf)
        buf.extend(raw)
        buf.extend(b'\x00' * ((4 - len(buf) % 4) % 4))   # 4-byte align

        bv: dict = {'buffer': 0, 'byteOffset': offset, 'byteLength': len(raw)}
        if target is not None:
            bv['target'] = target
        buffer_views.append(bv)

        acc: dict = {
            'bufferView':    len(buffer_views) - 1,
            'componentType': comp_type,
            'count':         data.shape[0],
            'type':          acc_type,
        }
        if acc_type == 'SCALAR':
            acc['min'] = [float(data.min())]
            acc['max'] = [float(data.max())]
        elif acc_type in ('VEC3', 'VEC4'):
            acc['min'] = data.min(axis=0).tolist()
            acc['max'] = data.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    # shared base POSITION (mesh + optional skeleton)
    pos_acc = _add(all_base, 5126, 'VEC3', target=34962)

    # mesh triangle indices (into [0, V))
    mesh_idx_dtype = np.uint16 if V_all <= 65535 else np.uint32
    mesh_idx_comp  = 5123       if V_all <= 65535 else 5125
    mesh_idx_acc = _add(faces_np.flatten().astype(mesh_idx_dtype),
                        mesh_idx_comp, 'SCALAR', target=34963)

    # GB ellipsoid index accessor (one TRIANGLES primitive for all S ellipsoids)
    ell_idx_acc = None
    if has_gb:
        # for GB s, indices V + s*K + _ICO_TRIS — 20 triangles per ellipsoid
        ell_offset = V
        ell_indices = np.empty((S * _ICO_TRIS.shape[0], 3), dtype=np.int32)
        for s in range(S):
            ell_indices[s * _ICO_TRIS.shape[0] : (s + 1) * _ICO_TRIS.shape[0]] = (
                _ICO_TRIS + ell_offset + s * K
            )
        ell_idx_acc = _add(
            ell_indices.flatten().astype(mesh_idx_dtype),
            mesh_idx_comp, 'SCALAR', target=34963,
        )

    # skeleton index accessors
    cube_idx_acc = None
    bone_idx_acc = None
    if has_skel:
        # joint cube indices: for each joint j, indices V + 8*j + (0..7) used as triangles
        cube_offset = V
        cube_indices = np.empty((J * _CUBE_TRIS.shape[0], 3), dtype=np.int32)
        for j in range(J):
            cube_indices[j * _CUBE_TRIS.shape[0] : (j + 1) * _CUBE_TRIS.shape[0]] = (
                _CUBE_TRIS + cube_offset + j * 8
            )
        cube_idx_acc = _add(
            cube_indices.flatten().astype(mesh_idx_dtype),
            mesh_idx_comp, 'SCALAR', target=34963,
        )

        # bone indices: 2*B consecutive indices starting at V + J*8
        bone_offset = V + J * 8
        bone_indices = np.arange(2 * B, dtype=np.int32) + bone_offset
        bone_idx_acc = _add(
            bone_indices.astype(mesh_idx_dtype),
            mesh_idx_comp, 'SCALAR', target=34963,
        )

    # morph targets (displacement from base, applied to the full shared buffer)
    target_accs: list[int] = []
    for t in range(1, T):
        disp = np.nan_to_num(_morph(t), nan=0.0)
        target_accs.append(_add(disp, 5126, 'VEC3'))

    # animation on morph weights (one-hot per keyframe, STEP interpolated)
    anim_section = None
    if T > 1:
        timestamps = np.arange(T, dtype=np.float32) / fps
        time_acc   = _add(timestamps, 5126, 'SCALAR')

        # T keyframes * (T-1) morph weights, flattened row-major
        weights = np.zeros(T * (T - 1), dtype=np.float32)
        for t in range(1, T):
            weights[t * (T - 1) + (t - 1)] = 1.0
        weights_acc = _add(weights, 5126, 'SCALAR')

        anim_section = [{
            'samplers': [{'input': time_acc, 'output': weights_acc,
                          'interpolation': 'STEP'}],
            'channels': [{'sampler': 0, 'target': {'node': 0, 'path': 'weights'}}],
        }]

    # primitives
    # material 0 = semi-transparent grey (mesh)
    # material 1 = opaque bright red (joints)    [skeleton mode]
    # material 2 = opaque bright yellow (bones)  [skeleton mode]
    # material 3 = opaque cyan (GB ellipsoids)   [GB mode]
    materials = [
        {'pbrMetallicRoughness':
            {'baseColorFactor': [0.8, 0.8, 0.8, 0.35]},
         'alphaMode': 'BLEND'},
        {'pbrMetallicRoughness':
            {'baseColorFactor': [0.9, 0.15, 0.15, 1.0],
             'metallicFactor': 0.0, 'roughnessFactor': 0.8}},
        {'pbrMetallicRoughness':
            {'baseColorFactor': [0.95, 0.85, 0.1, 1.0],
             'metallicFactor': 0.0, 'roughnessFactor': 0.8}},
        {'pbrMetallicRoughness':
            {'baseColorFactor': [0.15, 0.75, 0.85, 1.0],
             'metallicFactor': 0.0, 'roughnessFactor': 0.5}},
    ]

    primitives: list[dict] = []

    mesh_prim = {
        'attributes': {'POSITION': pos_acc},
        'indices':    mesh_idx_acc,
        'material':   0,
    }
    if target_accs:
        mesh_prim['targets'] = [{'POSITION': ta} for ta in target_accs]
    primitives.append(mesh_prim)

    if has_skel:
        cube_prim = {
            'attributes': {'POSITION': pos_acc},
            'indices':    cube_idx_acc,
            'material':   1,
        }
        if target_accs:
            cube_prim['targets'] = [{'POSITION': ta} for ta in target_accs]
        primitives.append(cube_prim)

        bone_prim = {
            'attributes': {'POSITION': pos_acc},
            'indices':    bone_idx_acc,
            'material':   2,
            'mode':       1,   # LINES
        }
        if target_accs:
            bone_prim['targets'] = [{'POSITION': ta} for ta in target_accs]
        primitives.append(bone_prim)

    if has_gb:
        ell_prim = {
            'attributes': {'POSITION': pos_acc},
            'indices':    ell_idx_acc,
            'material':   3,
        }
        if target_accs:
            ell_prim['targets'] = [{'POSITION': ta} for ta in target_accs]
        primitives.append(ell_prim)

    mesh_def: dict = {'primitives': primitives}
    if target_accs:
        # mesh-level weights control blending; one weight per morph target,
        # applied to all primitives that declare matching targets.
        mesh_def['weights'] = [0.0] * len(target_accs)

    # materials list — trim unused ones based on which overlay is active
    if has_skel:
        materials_used = materials[:3]           # mesh + joints + bones
    elif has_gb:
        materials_used = [materials[0], materials[3]]   # mesh + GB ellipsoids
        # remap ellipsoid primitive's material index from 3 → 1 in the trimmed list
        primitives[-1]['material'] = 1
    else:
        materials_used = [materials[0]]          # mesh only

    gltf: dict = {
        'asset':       {'version': '2.0', 'generator': 's1_benchmark'},
        'scene':       0,
        'scenes':      [{'nodes': [0]}],
        'nodes':       [{'mesh': 0}],
        'meshes':      [mesh_def],
        'materials':   materials_used,
        'accessors':   accessors,
        'bufferViews': buffer_views,
        'buffers':     [{'byteLength': len(buf)}],
    }
    if anim_section is not None:
        gltf['animations'] = anim_section

    # -------------------------------------------------------------------- pack GLB
    json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    json_bytes += b' ' * ((4 - len(json_bytes) % 4) % 4)

    bin_bytes = bytes(buf)
    bin_bytes += b'\x00' * ((4 - len(bin_bytes) % 4) % 4)

    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<II',   len(json_bytes), 0x4E4F534A))   # JSON
        f.write(json_bytes)
        f.write(struct.pack('<II',   len(bin_bytes),  0x004E4942))   # BIN
        f.write(bin_bytes)


# ============================================================================
# Static pair-comparison GLB
# ----------------------------------------------------------------------------
# Used by the frame-pair benchmark to dump a single static GLB per sample with
# `target` on the left and `fitted` on the right. No morph targets, no
# animation. Skeleton / GB overlay (optional) is drawn on the `fitted` side
# only, so the `target` side stays clean for comparison.
# ============================================================================


def _build_ellipsoid_verts_single(
    center:      np.ndarray,   # (S, 3)
    scaling:     np.ndarray,   # (S, 3)
    orientation: np.ndarray,   # (S, 4)
) -> np.ndarray:               # (S, K, 3)
    """Single-frame variant of `_build_ellipsoid_verts`."""
    return _build_ellipsoid_verts(
        center.astype(np.float32)[None],
        scaling.astype(np.float32)[None],
        orientation.astype(np.float32)[None],
    )[0]


def _weight_weighted_anchors_single(
    verts:    np.ndarray,    # (V, 3)
    W:        np.ndarray,    # (V, J)
    fallback: np.ndarray,    # (J, 3)
) -> np.ndarray:             # (J, 3)
    """Single-frame variant of `_weight_weighted_anchors`."""
    return _weight_weighted_anchors(
        verts.astype(np.float32)[None],
        W.astype(np.float32),
        fallback.astype(np.float32)[None],
    )[0]


# ----------------------------------------------------------------------------
# Skeleton primitives (sphere joints + cylinder bones).
# Ported from UniRig_on_dt4d/scripts/make_rigged_glb.py:make_sphere/make_cylinder.
# ----------------------------------------------------------------------------


def _make_sphere(center: np.ndarray, radius: float,
                 lat: int = 8, lon: int = 12
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Sphere mesh around `center`. Returns (verts (N,3) f32, faces (F,3) i32)."""
    verts: list = []
    faces: list = []
    for i in range(lat + 1):
        theta = np.pi * i / lat
        for j in range(lon):
            phi = 2 * np.pi * j / lon
            verts.append([
                radius * np.sin(theta) * np.cos(phi),
                radius * np.cos(theta),
                radius * np.sin(theta) * np.sin(phi),
            ])
    for i in range(lat):
        for j in range(lon):
            a = i * lon + j
            b = i * lon + (j + 1) % lon
            c = (i + 1) * lon + j
            d = (i + 1) * lon + (j + 1) % lon
            faces += [[a, c, b], [b, c, d]]
    v = (np.array(verts, dtype=np.float32) + np.asarray(center, dtype=np.float32))
    return v, np.array(faces, dtype=np.int32)


def _make_cylinder(p1: np.ndarray, p2: np.ndarray, radius: float,
                   segments: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Cylinder mesh from `p1` to `p2`. Returns (verts (2*S,3) f32, faces (F,3) i32)."""
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    axis = p2 - p1
    length = float(np.linalg.norm(axis))
    if length < 1e-8:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    axis /= length

    up = np.array([0, 1, 0], dtype=np.float64)
    if abs(np.dot(axis, up)) > 0.99:
        up = np.array([1, 0, 0], dtype=np.float64)
    perp1 = np.cross(axis, up); perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(axis, perp1)

    angles = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.stack([
        np.cos(a) * perp1 + np.sin(a) * perp2 for a in angles
    ]) * radius

    bottom = (ring + p1).astype(np.float32)
    top    = (ring + p2).astype(np.float32)
    verts  = np.concatenate([bottom, top], axis=0)
    faces: list = []
    for i in range(segments):
        j = (i + 1) % segments
        faces += [[i, j, segments + i], [j, segments + j, segments + i]]
    return verts, np.array(faces, dtype=np.int32)


def _build_pair_skeleton_geo(
    joints:        np.ndarray,    # (J, 3) posed joint positions for the FITTED mesh
    parents:       list,
    mesh_bbox_diag: float,
    skel_scale:    float = 0.015,
) -> dict:
    """Build sphere/cylinder skeleton geometry for one posed skeleton.

    Returns a dict with 6 ndarrays:
        joints_v / joints_f  — non-root joint spheres
        root_v   / root_f    — root joint sphere
        bones_v  / bones_f   — parent->child cylinders
    """
    J = len(joints)
    radius = max(mesh_bbox_diag * skel_scale, 1e-3)
    bone_radius = radius * 0.35
    root_idx = next(i for i, p in enumerate(parents) if p is None)

    joints_v, joints_f = [], []
    j_off = 0
    for i in range(J):
        if i == root_idx:
            continue
        v, f = _make_sphere(joints[i], radius)
        joints_v.append(v); joints_f.append(f + j_off); j_off += len(v)

    root_v, root_f = _make_sphere(joints[root_idx], radius)

    bones_v, bones_f = [], []
    b_off = 0
    for i in range(J):
        p = parents[i]
        if p is None:
            continue
        v, f = _make_cylinder(joints[int(p)], joints[i], bone_radius)
        if len(v):
            bones_v.append(v); bones_f.append(f + b_off); b_off += len(v)

    def _stack(vs, fs, dim):
        if not vs:
            return (np.zeros((0, 3), np.float32), np.zeros((0, dim), np.int32))
        return (np.concatenate(vs, 0).astype(np.float32),
                np.concatenate(fs, 0).astype(np.int32))

    jv, jf = _stack(joints_v, joints_f, 3)
    bv, bf = _stack(bones_v,  bones_f,  3)
    return {
        'joints_v': jv, 'joints_f': jf,
        'root_v':   root_v.astype(np.float32),
        'root_f':   root_f.astype(np.int32),
        'bones_v':  bv, 'bones_f': bf,
    }


def write_pair_glb(
    rest_verts:     np.ndarray,             # (V, 3)  UniRig "frame 0" rest pose
    target_verts:   np.ndarray,             # (V, 3)  ground truth (motion_tgt[frame_tgt])
    fitted_verts:   np.ndarray,             # (V, 3)  optimized fit
    faces:          np.ndarray,             # (F, 3)
    save_path:      str | Path,
    *,
    gap_scale:      float = 1.5,
    # --- skeleton overlay (rest + fitted only; target has no GT skeleton) ---
    rest_joints:    np.ndarray | None = None,   # (J, 3) rig.npz.joints
    fitted_joints:  np.ndarray | None = None,   # (J, 3) joints_seq[0]
    rigging:        Rigging | None    = None,   # parents + weights
    # --- gb overlay (rest + fitted) ---
    rest_gb:        dict | None       = None,
    fitted_gb:      dict | None       = None,
    skeleton_scale: float = 0.015,
    rest_alpha:     float = 0.20,
    target_alpha:   float = 0.20,
    fitted_alpha:   float = 0.30,
) -> None:
    """Write a static 3-panel GLB: rest pose | target | fitted.

    Layout (x-axis):
        rest    at -gap          (left)    — UniRig's frame 0 input
        target  at  0            (middle)  — ground truth at motion_tgt[frame_tgt]
        fitted  at +gap          (right)   — optimizer's output
    where gap = gap_scale * extent.x of the combined bbox.

    Skeletons (sphere joints + cylinder bones, UniRig-style emissive materials)
    are drawn on the rest and fitted panels only. The target panel has no
    skeleton — dt4d.hdf5 stores no GT joint animation.

    Skeleton mode: pass `rest_joints`, `fitted_joints`, and `rigging`.
    GB mode:       pass `rest_gb` and `fitted_gb`.
    The two modes are mutually exclusive.
    """
    has_skel = (rest_joints is not None) or (fitted_joints is not None)
    has_gb   = (rest_gb     is not None) or (fitted_gb     is not None)
    if has_skel and has_gb:
        raise ValueError("skeleton overlay and GB overlay are mutually exclusive")
    if has_skel:
        if rest_joints is None or fitted_joints is None or rigging is None:
            raise ValueError("skeleton mode needs rest_joints, fitted_joints, AND rigging")
    if has_gb:
        if rest_gb is None or fitted_gb is None:
            raise ValueError("GB mode needs both rest_gb and fitted_gb")

    rest_verts   = np.ascontiguousarray(rest_verts,   dtype=np.float32)
    target_verts = np.ascontiguousarray(target_verts, dtype=np.float32)
    fitted_verts = np.ascontiguousarray(fitted_verts, dtype=np.float32)
    faces_np     = np.ascontiguousarray(faces,        dtype=np.int32)
    V, _ = rest_verts.shape
    assert target_verts.shape == (V, 3) and fitted_verts.shape == (V, 3), \
        f'shape disagreement: rest={rest_verts.shape}  target={target_verts.shape}  fitted={fitted_verts.shape}'

    # ---- placement: center each mesh on its own bbox, then x-shift apart ----
    # Each frame may have its own root translation (different absolute world
    # positions across rest / target / fitted), so a pure x-shift would leave
    # them unaligned in y / z. We instead center each mesh on its bbox center
    # and translate that center to (-gap, 0, 0) / (0, 0, 0) / (+gap, 0, 0) —
    # this keeps the three panels vertically aligned while only the x offset
    # differs.
    def _bbox_center(v: np.ndarray) -> np.ndarray:
        return 0.5 * (v.max(0) + v.min(0))

    rest_center   = _bbox_center(rest_verts)
    target_center = _bbox_center(target_verts)
    fitted_center = _bbox_center(fitted_verts)

    # gap based on the widest x-extent across the three meshes — ensures no overlap
    ext_x = max(
        float(rest_verts[:, 0].max()   - rest_verts[:, 0].min()),
        float(target_verts[:, 0].max() - target_verts[:, 0].min()),
        float(fitted_verts[:, 0].max() - fitted_verts[:, 0].min()),
    )
    gap = ext_x * gap_scale

    rest_shift   = (np.array([-gap, 0.0, 0.0], dtype=np.float32) - rest_center  ).astype(np.float32)
    target_shift = (np.array([ 0.0, 0.0, 0.0], dtype=np.float32) - target_center).astype(np.float32)
    fitted_shift = (np.array([+gap, 0.0, 0.0], dtype=np.float32) - fitted_center).astype(np.float32)
    rest_shifted   = rest_verts   + rest_shift
    target_shifted = target_verts + target_shift
    fitted_shifted = fitted_verts + fitted_shift

    # ---- skeleton overlays (rest + fitted only) ----
    rest_skel_geo = fitted_skel_geo = None
    if has_skel:
        rest_anchors = _weight_weighted_anchors_single(
            rest_verts, rigging.weights, rest_joints,
        ) + rest_shift
        fitted_anchors = _weight_weighted_anchors_single(
            fitted_verts, rigging.weights, fitted_joints,
        ) + fitted_shift
        rest_diag   = float(np.linalg.norm(rest_verts.max(0)   - rest_verts.min(0)))
        fitted_diag = float(np.linalg.norm(fitted_verts.max(0) - fitted_verts.min(0)))
        rest_skel_geo = _build_pair_skeleton_geo(
            rest_anchors, rigging.parents, rest_diag, skel_scale=skeleton_scale,
        )
        fitted_skel_geo = _build_pair_skeleton_geo(
            fitted_anchors, rigging.parents, fitted_diag, skel_scale=skeleton_scale,
        )

    # ---- gb overlays (rest + fitted only) ----
    rest_ell_verts = fitted_ell_verts = None
    S = K = 0
    if has_gb:
        def _ell(gb: dict, shift: np.ndarray) -> np.ndarray:
            c = np.asarray(gb['center'],      dtype=np.float32)
            s = np.asarray(gb['scaling'],     dtype=np.float32)
            q = np.asarray(gb['orientation'], dtype=np.float32)
            return _build_ellipsoid_verts_single(c, s, q) + shift
        rest_ell  = _ell(rest_gb,   rest_shift)        # (S, K, 3)
        fitted_ell = _ell(fitted_gb, fitted_shift)
        S, K = rest_ell.shape[0], rest_ell.shape[1]
        rest_ell_verts   = rest_ell.reshape(S * K, 3).astype(np.float32)
        fitted_ell_verts = fitted_ell.reshape(S * K, 3).astype(np.float32)

    # ---- GLB buffer ----
    buf: bytearray = bytearray()
    accessors:    list[dict] = []
    buffer_views: list[dict] = []

    def _add(data: np.ndarray, comp_type: int, acc_type: str,
             target: int | None = None) -> int:
        data = np.ascontiguousarray(data)
        raw  = data.tobytes()
        offset = len(buf)
        buf.extend(raw)
        buf.extend(b'\x00' * ((4 - len(buf) % 4) % 4))
        bv: dict = {'buffer': 0, 'byteOffset': offset, 'byteLength': len(raw)}
        if target is not None:
            bv['target'] = target
        buffer_views.append(bv)
        acc: dict = {
            'bufferView':    len(buffer_views) - 1,
            'componentType': comp_type,
            'count':         data.shape[0],
            'type':          acc_type,
        }
        if acc_type == 'SCALAR':
            acc['min'] = [float(data.min())]
            acc['max'] = [float(data.max())]
        elif acc_type in ('VEC3', 'VEC4'):
            acc['min'] = data.min(axis=0).tolist()
            acc['max'] = data.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    def _add_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple[int, int]:
        pos = _add(verts.astype(np.float32), 5126, 'VEC3', target=34962)
        n   = verts.shape[0]
        idx_dtype = np.uint16 if n <= 65535 else np.uint32
        idx_comp  = 5123       if n <= 65535 else 5125
        idx = _add(faces.flatten().astype(idx_dtype), idx_comp, 'SCALAR', target=34963)
        return pos, idx

    rest_pos,   rest_idx   = _add_mesh(rest_shifted,   faces_np)
    target_pos, target_idx = _add_mesh(target_shifted, faces_np)
    fitted_pos, fitted_idx = _add_mesh(fitted_shifted, faces_np)

    rest_skel_accs = fitted_skel_accs = None
    if has_skel and rest_skel_geo is not None:
        rj_pos, rj_idx = _add_mesh(rest_skel_geo['joints_v'], rest_skel_geo['joints_f'])
        rr_pos, rr_idx = _add_mesh(rest_skel_geo['root_v'],   rest_skel_geo['root_f'])
        rb_pos, rb_idx = _add_mesh(rest_skel_geo['bones_v'],  rest_skel_geo['bones_f'])
        rest_skel_accs = (rj_pos, rj_idx, rr_pos, rr_idx, rb_pos, rb_idx)
        fj_pos, fj_idx = _add_mesh(fitted_skel_geo['joints_v'], fitted_skel_geo['joints_f'])
        fr_pos, fr_idx = _add_mesh(fitted_skel_geo['root_v'],   fitted_skel_geo['root_f'])
        fb_pos, fb_idx = _add_mesh(fitted_skel_geo['bones_v'],  fitted_skel_geo['bones_f'])
        fitted_skel_accs = (fj_pos, fj_idx, fr_pos, fr_idx, fb_pos, fb_idx)

    rest_ell_accs = fitted_ell_accs = None
    if has_gb:
        ell_indices = np.empty((S * _ICO_TRIS.shape[0], 3), dtype=np.int32)
        for s in range(S):
            ell_indices[s * _ICO_TRIS.shape[0] : (s + 1) * _ICO_TRIS.shape[0]] = (
                _ICO_TRIS + s * K
            )
        re_pos, re_idx = _add_mesh(rest_ell_verts,   ell_indices)
        fe_pos, fe_idx = _add_mesh(fitted_ell_verts, ell_indices)
        rest_ell_accs   = (re_pos, re_idx)
        fitted_ell_accs = (fe_pos, fe_idx)

    # ---- materials ----
    # 0: rest mesh — translucent grey-blue (input pose)
    # 1: target mesh — translucent grey (ground truth, no overlay)
    # 2: fitted mesh — translucent blue (optimizer output)
    # then skeleton or gb overlay materials appended below
    materials: list[dict] = [
        {'name': 'rest_mesh',
         'pbrMetallicRoughness': {'baseColorFactor': [0.78, 0.80, 0.86, rest_alpha],
                                  'metallicFactor': 0.0, 'roughnessFactor': 1.0},
         'alphaMode': 'BLEND', 'doubleSided': True},
        {'name': 'target_mesh',
         'pbrMetallicRoughness': {'baseColorFactor': [0.78, 0.78, 0.78, target_alpha],
                                  'metallicFactor': 0.0, 'roughnessFactor': 1.0},
         'alphaMode': 'BLEND', 'doubleSided': True},
        {'name': 'fitted_mesh',
         'pbrMetallicRoughness': {'baseColorFactor': [0.30, 0.55, 0.95, fitted_alpha],
                                  'metallicFactor': 0.0, 'roughnessFactor': 1.0},
         'alphaMode': 'BLEND', 'doubleSided': True},
    ]
    primitives: list[dict] = [
        {'attributes': {'POSITION': rest_pos},   'indices': rest_idx,   'material': 0},
        {'attributes': {'POSITION': target_pos}, 'indices': target_idx, 'material': 1},
        {'attributes': {'POSITION': fitted_pos}, 'indices': fitted_idx, 'material': 2},
    ]

    if has_skel:
        # 3 / 4 / 5: joint_blue, joint_root_green, bone_orange (shared by both rest & fitted skeletons)
        materials.append(
            {'name': 'joint_blue',
             'pbrMetallicRoughness': {'baseColorFactor': [0.25, 0.45, 1.0, 1.0],
                                      'metallicFactor': 0.0, 'roughnessFactor': 0.3},
             'emissiveFactor': [0.10, 0.20, 0.80]})
        materials.append(
            {'name': 'joint_root_green',
             'pbrMetallicRoughness': {'baseColorFactor': [0.20, 0.85, 0.35, 1.0],
                                      'metallicFactor': 0.0, 'roughnessFactor': 0.3},
             'emissiveFactor': [0.10, 0.70, 0.20]})
        materials.append(
            {'name': 'bone_orange',
             'pbrMetallicRoughness': {'baseColorFactor': [1.0, 0.5, 0.2, 1.0],
                                      'metallicFactor': 0.0, 'roughnessFactor': 0.4},
             'emissiveFactor': [0.60, 0.25, 0.05]})
        m_joint, m_root, m_bone = 3, 4, 5
        for accs in (rest_skel_accs, fitted_skel_accs):
            jp, ji, rp, ri, bp, bi = accs
            primitives.append({'attributes': {'POSITION': jp}, 'indices': ji, 'material': m_joint})
            primitives.append({'attributes': {'POSITION': rp}, 'indices': ri, 'material': m_root})
            primitives.append({'attributes': {'POSITION': bp}, 'indices': bi, 'material': m_bone})

    if has_gb:
        materials.append(
            {'name': 'gb_ellipsoid',
             'pbrMetallicRoughness': {'baseColorFactor': [0.15, 0.75, 0.85, 0.6],
                                      'metallicFactor': 0.0, 'roughnessFactor': 0.5},
             'alphaMode': 'BLEND', 'doubleSided': True,
             'emissiveFactor': [0.05, 0.30, 0.40]})
        m_gb = 3
        for accs in (rest_ell_accs, fitted_ell_accs):
            ep, ei = accs
            primitives.append({'attributes': {'POSITION': ep}, 'indices': ei, 'material': m_gb})

    gltf: dict = {
        'asset':       {'version': '2.0', 'generator': 's1_benchmark.write_pair_glb'},
        'scene':       0,
        'scenes':      [{'nodes': [0]}],
        'nodes':       [{'mesh': 0}],
        'meshes':      [{'primitives': primitives}],
        'materials':   materials,
        'accessors':   accessors,
        'bufferViews': buffer_views,
        'buffers':     [{'byteLength': len(buf)}],
    }

    json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    json_bytes += b' ' * ((4 - len(json_bytes) % 4) % 4)
    bin_bytes  = bytes(buf)
    bin_bytes += b'\x00' * ((4 - len(bin_bytes) % 4) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<II',   len(json_bytes), 0x4E4F534A))   # JSON
        f.write(json_bytes)
        f.write(struct.pack('<II',   len(bin_bytes),  0x004E4942))   # BIN
        f.write(bin_bytes)
