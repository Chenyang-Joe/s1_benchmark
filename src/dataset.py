"""Dataset: walks a rigging directory, pairs each rig.npz with its HDF5 sequence.

One item == (animal, sequence) pair:
  - mesh_init    : (V, 3)     float32  — first frame of target, treated as rest pose
  - rigging_init : Rigging              — joints, weights, parents, names
  - seq_target   : (T, V, 3)  float32  — full target mesh sequence
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


# *ported from ref/dt4d_optimizer/optimizer/rig.py:Rig
@dataclass(frozen=True)
class Rigging:
    """Skeleton + skinning weights."""
    joints:  np.ndarray        # (J, 3)  float32 — rest-pose joint positions
    weights: np.ndarray        # (V, J)  float32 — per-vertex skinning weights
    parents: list              # length J; None for root, int for others
    names:   np.ndarray | None = None  # (J,) str — joint names, optional


@dataclass(frozen=True)
class GBRigging:
    """First-frame Gaussian-Bone rig, in world coordinates.

    Each GB is an ellipsoid with position (center), per-axis stiffness
    (scaling), and rotation (orientation quaternion, w,x,y,z). Sourced from
    `gb_caption.hdf5` at frame 0 and denormalized via the stored
    `reverse_transform`.
    """
    center:      np.ndarray   # (S, 3)  float32 — GB positions in world coords
    scaling:     np.ndarray   # (S, 3)  float32 — per-axis σ (world-scale units)
    orientation: np.ndarray   # (S, 4)  float32 — unit quaternion (w, x, y, z)


@dataclass(frozen=True)
class Item:
    """Identifier for one (animal, sequence) entry in the benchmark."""
    animal:   str
    sequence: str
    rig_path: Path
    hdf5_key: str              # e.g. "bear3EP/bear3EP_Idle3"


# *ported from ref/dt4d_optimizer/optimizer/rig.py:_parse_parents
def _parse_parents(parents_raw) -> list:
    parents = []
    for p in parents_raw:
        if p is None or (hasattr(p, '__int__') and int(p) < 0):
            parents.append(None)
        else:
            parents.append(int(p))
    return parents


def load_mesh(hdf5_path: str, item: Item) -> np.ndarray:
    """Load the rest-pose / first-frame vertices of the target sequence.

    (V, 3) float32. Frame 0 of the target sequence is used as v0, matching the
    reference's convention in ref/dt4d_optimizer/batch.py:103
        v0 = load_verts(hdf5_path, rig_key)[0]
    """
    with h5py.File(hdf5_path, 'r') as f:
        return f[item.hdf5_key]['vertices'][0].astype(np.float32)


# *ported from ref/dt4d_optimizer/optimizer/rig.py:load_rig
def load_rigging(rigging_result_path: str, item: Item) -> Rigging:
    """Load a rig.npz file into a Rigging dataclass.

    Required NPZ keys: joints, skin, parents. Optional: names.
    """
    data = np.load(str(item.rig_path), allow_pickle=True)
    return Rigging(
        joints  = data['joints'].astype(np.float32),
        weights = data['skin'].astype(np.float32),
        parents = _parse_parents(data['parents']),
        names   = data['names'] if 'names' in data else None,
    )


# *ported from ref/dt4d_optimizer/batch.py:load_verts
# *same structure as ref/dt4d_evaluator/batch.py:load_gt
def load_target_sequence(hdf5_path: str, item: Item) -> np.ndarray:
    """Load the full target mesh sequence. (T, V, 3) float32."""
    with h5py.File(hdf5_path, 'r') as f:
        return f[item.hdf5_key]['vertices'][:].astype(np.float32)


def load_faces(hdf5_path: str, item: Item) -> np.ndarray:
    """Load the shared face connectivity for this sequence. (F, 3) int32.

    Faces are static across frames — same topology every frame.
    """
    with h5py.File(hdf5_path, 'r') as f:
        return f[item.hdf5_key]['faces'][:].astype(np.int32)


def load_gb(gb_hdf5_path: str, item: Item) -> GBRigging:
    """Load frame-0 GB from the neural-rigging HDF5 and denormalize to world coords.

    The rigging model's output lives in a multi-stage normalized space. Its
    forward pipeline (stage1, DT4D dataset with y→z-up) is:
        v_swap       = (v_world.x, v_world.z, -v_world.y)         # Y-up to Z-up swap
        v_centered   = v_swap - mean_t                            # per-frame translation
        v_normalized = v_centered * ratio                         # global uniform scale, in [-1, 1]

    The network's `center` head uses a Sigmoid activation so the RAW value in
    the hdf5 lives in [0, 1]. To align with the normalized mesh (which lives
    in [-1, 1]) we first remap via `c_norm = 2*c_raw - 1`, then undo the two
    remaining normalizations using the stored `reverse_transform`:
        reverse_transform/global  (1, 4, 4) : uniform scale-back, diagonal = 1/ratio
        reverse_transform/frames  (T, 4, 4) : per-frame translation, row-vector
                                              convention (translation in last ROW)

    Full denorm chain (frame 0):
        c_norm       = 2 * c_raw - 1                        # [0,1] -> [-1,1]
        c_swap_world = c_norm * scale + mean_0              # undo normalize + center
        c_world      = (c_swap.x, -c_swap.z, c_swap.y)      # undo y→z-up swap

    Scaling σ follows the same scale factor (distances scale uniformly):
        sigma_world  = sigma_raw * scale                    # σ in [0, 1] → world units
    (No [0,1]→[-1,1] remap for σ since it's a magnitude, not a position.)
    Orientation is invariant under pure scale+translation; the axis un-swap
    IS a rotation, so we must un-swap the quaternion too — in (w, x, y, z)
    order, the y→z-up forward swap is a 90° rotation about +X, so its inverse
    is 90° about −X, i.e. multiply by q_unswap = [cos45, -sin45, 0, 0].

    *forward transforms: CANOR_GAUSS/src/stage1/datasets/utils.py
        :center_per_frame  (appends the "add-mean-back" matrix)
        :normalize_pcd_seq (appends the "scale-up" matrix)
    *y→z-up swap:          CANOR_GAUSS/src/stage1/datasets/dataset.py:310-313
    *sigmoid on center:    CANOR_GAUSS/src/stage1/models/modules/gb_regressor.py:26,44
    """
    with h5py.File(gb_hdf5_path, 'r') as f:
        g       = f[item.hdf5_key]
        center  = g['center'][0].astype(np.float32)        # (S, 3) in [0, 1]
        scaling = g['scaling'][0].astype(np.float32)       # (S, 3) in [0, 1]
        orient  = g['orientation'][0].astype(np.float32)   # (S, 4) unit quat (w,x,y,z)
        # uniform scale (top-3x3 diagonal of global)
        scale   = float(g['reverse_transform/global'][0, 0, 0])
        # per-frame translation at frame 0 (last row of a row-vector 4x4)
        t_f0    = g['reverse_transform/frames'][0, 3, :3].astype(np.float32)

    # 1) [0, 1] → normalized-mesh [-1, 1]
    c_norm = 2.0 * center - 1.0

    # 2) un-normalize: scale + per-frame translation  (still in y→z-up swap space)
    c_swap = c_norm * scale + t_f0                          # (S, 3)
    s_swap = scaling * scale                                # (S, 3)

    # 3) un-swap: (x, y, z)_swap → (x, -z, y)_ours  for POSITIONS
    c_world = np.stack([c_swap[:, 0], -c_swap[:, 2], c_swap[:, 1]], axis=-1)
    # σ is a magnitude → same axis permutation, no sign flip (|.| is sign-invariant)
    s_world = np.stack([s_swap[:, 0],  s_swap[:, 2], s_swap[:, 1]], axis=-1)

    # 4) un-swap quaternion: compose with inverse of (90° about +X) = (90° about -X)
    #    q_unswap = [cos(45°), -sin(45°), 0, 0]  (w, x, y, z)
    #    q_world = q_unswap ⊗ q_raw
    INV_SQRT2 = np.float32(1.0 / np.sqrt(2.0))
    qu_w, qu_x = INV_SQRT2, -INV_SQRT2
    qw, qx, qy, qz = orient[:, 0], orient[:, 1], orient[:, 2], orient[:, 3]
    # Hamilton product (w,x,y,z): (a,b,c,d) ⊗ (e,f,g,h)
    #   = (ae-bf-cg-dh, af+be+ch-dg, ag-bh+ce+df, ah+bg-cf+de)
    # with (a,b,c,d) = (qu_w, qu_x, 0, 0) this simplifies to:
    o_w =  qu_w * qw - qu_x * qx
    o_x =  qu_w * qx + qu_x * qw
    o_y =  qu_w * qy - qu_x * qz
    o_z =  qu_w * qz + qu_x * qy
    o_world = np.stack([o_w, o_x, o_y, o_z], axis=-1).astype(np.float32)

    return GBRigging(
        center      = c_world.astype(np.float32),
        scaling     = s_world.astype(np.float32),
        orientation = o_world,
    )


class Dataset:
    """Iterable over all (animal, sequence) items under a rigging directory.

    Directory layout expected (mirrors HDF5 layout, same as
    ref/dt4d_optimizer/batch.py:run_batch lines 72-80):
        rigging_result_path/
        └── <animal>/
            └── <sequence>/
                └── rig.npz
    """

    def __init__(
        self,
        hdf5_path:           str,
        rigging_result_path: str,
        *,
        gb_hdf5_path:        str | None = None,
        mode:                str = 'skeleton',
    ):
        """Args:
            hdf5_path: DT4D mesh HDF5 (source of vertices + faces)
            rigging_result_path: directory of rig.npz files for skeleton mode
            gb_hdf5_path: optional path to GB HDF5 (required when mode='gb')
            mode: 'skeleton' | 'gb' — decides which rigging gets loaded per item
        """
        if mode not in ('skeleton', 'gb'):
            raise ValueError(f"mode must be 'skeleton' or 'gb', got {mode!r}")
        if mode == 'gb' and gb_hdf5_path is None:
            raise ValueError("gb_hdf5_path is required when mode='gb'")

        self.hdf5_path            = hdf5_path
        self.rigging_result_path  = Path(rigging_result_path)
        self.gb_hdf5_path         = gb_hdf5_path
        self.mode                 = mode
        self.items: list[Item]    = self._discover_items()

    # *mirrors ref/dt4d_optimizer/batch.py:run_batch (rig walking, lines 72-80)
    def _discover_items(self) -> list[Item]:
        items: list[Item] = []
        for rig_path in sorted(self.rigging_result_path.glob('**/rig.npz')):
            seq_dir  = rig_path.parent
            sequence = seq_dir.name                # e.g. bear3EP_Idle3
            animal   = seq_dir.parent.name         # e.g. bear3EP
            hdf5_key = f'{animal}/{sequence}'      # e.g. bear3EP/bear3EP_Idle3
            items.append(Item(animal=animal, sequence=sequence,
                              rig_path=rig_path, hdf5_key=hdf5_key))
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        sample = {
            'item':         item,
            'mesh_init':    load_mesh(self.hdf5_path, item),
            'rigging_init': load_rigging(self.rigging_result_path, item),
            'seq_target':   load_target_sequence(self.hdf5_path, item),
            'faces':        load_faces(self.hdf5_path, item),
        }
        if self.mode == 'gb':
            sample['gb_init'] = load_gb(self.gb_hdf5_path, item)
        return sample
