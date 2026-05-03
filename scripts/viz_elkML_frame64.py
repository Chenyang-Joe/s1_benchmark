"""Single-frame viz for the elkML_Walk4 spike frame.

Writes two **static** (non-animated) GLBs into /tmp:
  - /tmp/elkML_Walk4_frame<T>_gt.glb      — GT mesh + red highlight spheres
                                            at the top-K worst vertices
  - /tmp/elkML_Walk4_frame<T>_fitted.glb  — Fitted mesh + red highlight spheres
                                            at the same vertex indices

The frame is the one with the largest per-vertex NN distance (= the worst
outlier spike) — determined automatically from
results/diagnostic/elkML_Walk4/per_vertex_nn_dist.npz.

seq_fitted at that frame is reconstructed without re-running the full fit
by replaying the saved (center_0, center_t, q_0, q_t) through
`deformation_std`.
"""
from __future__ import annotations

import os
import struct
import sys
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.chdir(_ROOT)
sys.path.insert(0, str(_ROOT))

import h5py
import numpy as np
import torch

from src.dataset import Item, load_gb                                    # noqa: E402
from src.gb_optimizer import (                                            # noqa: E402
    _compute_topology_weight_kring,
    deformation_std,
    get_gaussian_bone_weight,
)
from src.viz import _ICO_TRIS, _ICO_VERTS                                 # noqa: E402


# ---------- config ----------

HDF5_MESH = '/home/ubuntu/data/CMapdata/AMData/mesh_animation_dataset/dt4d.hdf5'
HDF5_GB   = '/home/ubuntu/data/CMapdata/AMData/gen_result/dt4d_120_gen_exp/gb_caption.hdf5'
ANIMAL    = 'elkML'
SEQUENCE  = 'elkML_Walk4'
HDF5_KEY  = f'{ANIMAL}/{SEQUENCE}'
DIAG_NPZ  = _ROOT / 'results' / 'diagnostic' / SEQUENCE / 'per_vertex_nn_dist.npz'
TOP_K     = 10                                 # how many vertices to highlight
DEVICE    = 'cuda'
OUT_GT    = Path('/tmp') / f'{SEQUENCE}_frame{{t}}_gt.glb'
OUT_FIT   = Path('/tmp') / f'{SEQUENCE}_frame{{t}}_fitted.glb'


# ---------- load diagnostic npz + pick the spike frame ----------

print(f'[viz] loading {DIAG_NPZ}')
diag = np.load(DIAG_NPZ)
dist       = diag['dist']              # (T, V)
gb_center  = diag['gb_center']         # (T, S, 3)
gb_orient  = diag['gb_orient']         # (T, S, 4)
top_var_v  = diag['top_var_v']         # (TOP_K,) vertex indices

T, V = dist.shape
# the single worst spike: (t, v) = argmax of dist
flat = int(dist.argmax())
t_spike, v_spike = flat // V, flat % V
print(f'[viz] worst spike @ t={t_spike}, v={v_spike}, d={dist[t_spike, v_spike]:.6f}')

highlight_idx = np.asarray(top_var_v[:TOP_K], dtype=np.int64)
print(f'[viz] highlighting top-{TOP_K} worst vertices: {highlight_idx.tolist()}')


# ---------- load mesh + rig ----------

with h5py.File(HDF5_MESH, 'r') as f:
    gt_seq = f[HDF5_KEY]['vertices'][:].astype(np.float32)   # (T, V, 3)
    faces  = f[HDF5_KEY]['faces'][:].astype(np.int32)
mesh_init = gt_seq[0].copy()
print(f'[viz] mesh loaded: T={gt_seq.shape[0]}  V={gt_seq.shape[1]}  F={faces.shape[0]}')

dummy_item = Item(ANIMAL, SEQUENCE, Path('/'), HDF5_KEY)
gb_0 = load_gb(HDF5_GB, dummy_item)
S = gb_0.center.shape[0]


# ---------- reconstruct seq_fitted[t_spike] via deformation_std ----------

print(f'[viz] reconstructing fitted mesh at frame {t_spike} ...')
v0_t     = torch.tensor(mesh_init,          device=DEVICE, dtype=torch.float32)
faces_t  = torch.tensor(faces,              device=DEVICE, dtype=torch.long)
c0_t     = torch.tensor(gb_0.center,        device=DEVICE, dtype=torch.float32)
s0_t     = torch.tensor(gb_0.scaling,       device=DEVICE, dtype=torch.float32)
q0_t     = torch.tensor(gb_0.orientation,   device=DEVICE, dtype=torch.float32)
ct_t     = torch.tensor(gb_center[t_spike], device=DEVICE, dtype=torch.float32)
qt_t     = torch.tensor(gb_orient[t_spike], device=DEVICE, dtype=torch.float32)

with torch.no_grad():
    tw = _compute_topology_weight_kring(v0_t, faces_t, c0_t)            # (S, V)
    w  = get_gaussian_bone_weight(v0_t, c0_t, s0_t, q0_t, tw)            # (V, S)
    fitted_frame = deformation_std(v0_t, c0_t, q0_t, ct_t, qt_t, w)      # (V, 3)
fitted_np = fitted_frame.detach().cpu().numpy().astype(np.float32)
gt_np     = gt_seq[t_spike].astype(np.float32)


# ---------- minimal static-mesh GLB writer with highlight markers ----------

def _write_static_glb(
    mesh_verts:      np.ndarray,    # (V, 3) float32
    faces:           np.ndarray,    # (F, 3) int32
    highlight_verts: np.ndarray,    # (K, 3) float32  — centers of K spherical markers
    marker_scale:    float,         # ico radius in world units
    save_path:       Path,
) -> None:
    """Write a static (no animation) GLB with two primitives:
         prim 0 (TRIANGLES): grey semi-transparent mesh
         prim 1 (TRIANGLES): red icosahedra at `highlight_verts`
    Reuses _ICO_VERTS / _ICO_TRIS from src/viz.py.
    """
    V_m = mesh_verts.shape[0]
    K   = highlight_verts.shape[0]
    Kv  = _ICO_VERTS.shape[0]

    # build highlight geometry: one icosahedron per highlight point
    ico_scaled = marker_scale * _ICO_VERTS                              # (Kv, 3)
    marker_verts = (highlight_verts[:, None, :] + ico_scaled[None, :, :]).reshape(K * Kv, 3)

    all_verts = np.concatenate([mesh_verts, marker_verts], axis=0).astype(np.float32)
    V_all = V_m + K * Kv

    # ---------- pack GLB ----------
    buf: bytearray = bytearray()
    accessors: list[dict] = []
    buffer_views: list[dict] = []

    def _add(data: np.ndarray, comp_type: int, acc_type: str,
             target: int | None = None) -> int:
        data = np.ascontiguousarray(data)
        raw = data.tobytes()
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
        if acc_type == 'VEC3':
            acc['min'] = data.min(axis=0).tolist()
            acc['max'] = data.max(axis=0).tolist()
        elif acc_type == 'SCALAR':
            acc['min'] = [int(data.min())]
            acc['max'] = [int(data.max())]
        accessors.append(acc)
        return len(accessors) - 1

    pos_acc = _add(all_verts, 5126, 'VEC3', target=34962)

    idx_dtype = np.uint16 if V_all <= 65535 else np.uint32
    idx_comp  = 5123       if V_all <= 65535 else 5125

    # mesh triangle indices into [0, V_m)
    mesh_idx_acc = _add(
        faces.flatten().astype(idx_dtype), idx_comp, 'SCALAR', target=34963
    )

    # marker triangle indices into [V_m, V_all)
    marker_indices = np.empty((K * _ICO_TRIS.shape[0], 3), dtype=np.int32)
    for k in range(K):
        marker_indices[k * _ICO_TRIS.shape[0] : (k + 1) * _ICO_TRIS.shape[0]] = (
            _ICO_TRIS + V_m + k * Kv
        )
    marker_idx_acc = _add(
        marker_indices.flatten().astype(idx_dtype), idx_comp, 'SCALAR', target=34963
    )

    materials = [
        # mesh: semi-transparent grey so markers show through
        {'pbrMetallicRoughness':
            {'baseColorFactor': [0.8, 0.8, 0.8, 0.35]},
         'alphaMode': 'BLEND'},
        # marker: opaque bright red
        {'pbrMetallicRoughness':
            {'baseColorFactor': [0.95, 0.1, 0.1, 1.0],
             'metallicFactor': 0.0, 'roughnessFactor': 0.4}},
    ]

    primitives = [
        {'attributes': {'POSITION': pos_acc}, 'indices': mesh_idx_acc,   'material': 0},
        {'attributes': {'POSITION': pos_acc}, 'indices': marker_idx_acc, 'material': 1},
    ]

    gltf = {
        'asset':       {'version': '2.0', 'generator': 's1_benchmark/diag'},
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
    bin_bytes = bytes(buf)
    bin_bytes += b'\x00' * ((4 - len(bin_bytes) % 4) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<II',   len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack('<II',   len(bin_bytes),  0x004E4942))
        f.write(bin_bytes)


# marker size: ~1% of mesh bbox diag (visible but not overwhelming)
bbox_diag = float(np.linalg.norm(gt_np.max(0) - gt_np.min(0)))
marker_scale = 0.01 * bbox_diag
print(f'[viz] mesh bbox diag = {bbox_diag:.4f}; marker ico radius = {marker_scale:.4f}')

# GT: highlight markers at GT vertex positions
gt_path = Path(str(OUT_GT).format(t=t_spike))
_write_static_glb(
    mesh_verts      = gt_np,
    faces           = faces,
    highlight_verts = gt_np[highlight_idx],
    marker_scale    = marker_scale,
    save_path       = gt_path,
)
print(f'[viz] wrote {gt_path}')

# Fitted: highlight markers at FITTED vertex positions (the ones that drifted)
fit_path = Path(str(OUT_FIT).format(t=t_spike))
_write_static_glb(
    mesh_verts      = fitted_np,
    faces           = faces,
    highlight_verts = fitted_np[highlight_idx],
    marker_scale    = marker_scale,
    save_path       = fit_path,
)
print(f'[viz] wrote {fit_path}')


# ---------- also print the per-highlight-vertex residual to the console ----------

print()
print(f'--- per-highlight residual at frame {t_spike} ---')
print(f'{"v":>6}  {"||fit-gt||":>12}  {"fit xyz":>30}  {"gt xyz":>30}')
for v in highlight_idx:
    d = float(np.linalg.norm(fitted_np[v] - gt_np[v]))
    f_xyz = fitted_np[v]
    g_xyz = gt_np[v]
    print(f'{v:>6}  {d:>12.6f}  '
          f'[{f_xyz[0]:+.3f} {f_xyz[1]:+.3f} {f_xyz[2]:+.3f}]  '
          f'[{g_xyz[0]:+.3f} {g_xyz[1]:+.3f} {g_xyz[2]:+.3f}]')
