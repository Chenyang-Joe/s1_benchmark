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
