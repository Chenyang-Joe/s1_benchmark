"""Dataset: load frame-pair samples from a manifest file.

A manifest pins the exact (animal, motion_src, motion_tgt, frame_tgt) entries
sampled once via `scripts/build_pair_manifest.py`, so different rigging methods
evaluate against an identical pair set.

Each dataset item == one entry from the manifest. Iteration yields:
    {
        'item':         Item,
        'rigging_init': Rigging,                 # rig from motion_src
        'mesh_init':    np.ndarray (V, 3),       # = hdf5[motion_src][0]   (rest pose)
        'target_frame': np.ndarray (V, 3),       # = hdf5[motion_tgt][frame_tgt]
        'faces':        np.ndarray (F, 3),       # from motion_tgt
        'gb_init':      GBRigging,               # only when mode='gb'
    }
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


# *ported from ref/dt4d_optimizer/optimizer/rig.py:Rig
@dataclass(frozen=True)
class Rigging:
    """Skeleton + skinning weights."""
    joints:  np.ndarray        # (J, 3)  float32
    weights: np.ndarray        # (V, J)  float32
    parents: list              # length J; None for root
    names:   np.ndarray | None = None


@dataclass(frozen=True)
class GBRigging:
    """First-frame Gaussian-Bone rig, in world coordinates."""
    center:      np.ndarray   # (S, 3)  float32
    scaling:     np.ndarray   # (S, 3)  float32
    orientation: np.ndarray   # (S, 4)  float32 (w, x, y, z)


@dataclass(frozen=True)
class Item:
    """One frame-pair sample.

    motion_src provides the rig + rest pose (= motion_src[0]).
    motion_tgt provides the target frame.
    For 'per_motion' pairs, motion_src == motion_tgt.
    """
    animal:       str
    motion_src:   str
    motion_tgt:   str
    frame_tgt:    int
    rig_path:     Path        # rig.npz of motion_src
    hdf5_key_src: str         # f"{animal}/{motion_src}"
    hdf5_key_tgt: str         # f"{animal}/{motion_tgt}"
    pair_kind:    str         # 'per_motion' | 'cross_motion'


# *ported from ref/dt4d_optimizer/optimizer/rig.py:_parse_parents
def _parse_parents(parents_raw) -> list:
    parents = []
    for p in parents_raw:
        if p is None or (hasattr(p, '__int__') and int(p) < 0):
            parents.append(None)
        else:
            parents.append(int(p))
    return parents


def load_frame(hdf5_path: str, hdf5_key: str, frame_idx: int) -> np.ndarray:
    """Load one frame of vertices. (V, 3) float32."""
    with h5py.File(hdf5_path, 'r') as f:
        return f[f'{hdf5_key}/vertices'][frame_idx].astype(np.float32)


# *ported from ref/dt4d_optimizer/optimizer/rig.py:load_rig
def load_rigging(rig_path: Path) -> Rigging:
    """Load a rig.npz into a Rigging dataclass.

    Required NPZ keys: joints, skin, parents. Optional: names.
    """
    data = np.load(str(rig_path), allow_pickle=True)
    return Rigging(
        joints  = data['joints'].astype(np.float32),
        weights = data['skin'].astype(np.float32),
        parents = _parse_parents(data['parents']),
        names   = data['names'] if 'names' in data else None,
    )


def load_faces(hdf5_path: str, hdf5_key: str) -> np.ndarray:
    """Load shared face connectivity for a sequence. (F, 3) int32."""
    with h5py.File(hdf5_path, 'r') as f:
        return f[f'{hdf5_key}/faces'][:].astype(np.int32)


def load_gb(gb_hdf5_path: str, hdf5_key: str) -> GBRigging:
    """Load frame-0 GB from the neural-rigging HDF5, denormalized to world coords.

    See the original docstring in earlier revisions for the full denorm chain;
    logic is unchanged.
    """
    with h5py.File(gb_hdf5_path, 'r') as f:
        g       = f[hdf5_key]
        center  = g['center'][0].astype(np.float32)
        scaling = g['scaling'][0].astype(np.float32)
        orient  = g['orientation'][0].astype(np.float32)
        scale   = float(g['reverse_transform/global'][0, 0, 0])
        t_f0    = g['reverse_transform/frames'][0, 3, :3].astype(np.float32)

    c_norm = 2.0 * center - 1.0
    c_swap = c_norm * scale + t_f0
    s_swap = scaling * scale

    # un-swap (y -> z up): position (x, y, z) -> (x, -z, y)
    c_world = np.stack([c_swap[:, 0], -c_swap[:, 2], c_swap[:, 1]], axis=-1)
    s_world = np.stack([s_swap[:, 0],  s_swap[:, 2], s_swap[:, 1]], axis=-1)

    INV_SQRT2 = np.float32(1.0 / np.sqrt(2.0))
    qu_w, qu_x = INV_SQRT2, -INV_SQRT2
    qw, qx, qy, qz = orient[:, 0], orient[:, 1], orient[:, 2], orient[:, 3]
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
    """Manifest-driven iterable of frame-pair samples.

    Construction loads `manifest_path`, picks the entries for `pair_kind`, then
    eagerly checks that every required `rig.npz` exists under
    `rigging_result_path`. Missing rigs are reported as a single batched error
    so you fix all of them in one go.

    Layout expected for the rigging dir:
        <rigging_result_path>/<animal>/<motion>/rig.npz
    """

    def __init__(
        self,
        hdf5_path:           str,
        rigging_result_path: str,
        manifest_path:       str,
        *,
        gb_hdf5_path:        str | None = None,
        mode:                str = 'skeleton',     # 'skeleton' | 'gb'
        pair_kind:           str = 'per_motion',   # 'per_motion' | 'cross_motion'
    ):
        if mode not in ('skeleton', 'gb'):
            raise ValueError(f"mode must be 'skeleton' or 'gb', got {mode!r}")
        if mode == 'gb' and gb_hdf5_path is None:
            raise ValueError("gb_hdf5_path is required when mode='gb'")
        if pair_kind not in ('per_motion', 'cross_motion'):
            raise ValueError(
                f"pair_kind must be 'per_motion' or 'cross_motion', got {pair_kind!r}"
            )

        self.hdf5_path           = hdf5_path
        self.rigging_result_path = Path(rigging_result_path)
        self.manifest_path       = Path(manifest_path)
        self.gb_hdf5_path        = gb_hdf5_path
        self.mode                = mode
        self.pair_kind           = pair_kind

        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f'manifest not found: {self.manifest_path}\n'
                f'  generate one with: python scripts/build_pair_manifest.py ...'
            )

        manifest = json.loads(self.manifest_path.read_text())
        self.config = manifest.get('config', {})
        if pair_kind not in manifest:
            raise KeyError(
                f"manifest has no '{pair_kind}' section; keys: {list(manifest.keys())}"
            )
        entries: list[dict] = manifest[pair_kind]

        self.items: list[Item] = []
        missing: list[str] = []
        for e in entries:
            rig_path = (
                self.rigging_result_path / e['animal'] / e['motion_src'] / 'rig.npz'
            )
            # gb mode never reads rig.npz (gb_optimizer works off GB params),
            # so don't fail on missing skeleton rigs in that mode.
            if mode == 'skeleton' and not rig_path.exists():
                missing.append(str(rig_path))
            self.items.append(Item(
                animal       = e['animal'],
                motion_src   = e['motion_src'],
                motion_tgt   = e['motion_tgt'],
                frame_tgt    = int(e['frame_tgt']),
                rig_path     = rig_path,
                hdf5_key_src = f"{e['animal']}/{e['motion_src']}",
                hdf5_key_tgt = f"{e['animal']}/{e['motion_tgt']}",
                pair_kind    = pair_kind,
            ))

        if missing:
            preview = '\n  '.join(missing[:10])
            more    = f'\n  ... and {len(missing) - 10} more' if len(missing) > 10 else ''
            raise FileNotFoundError(
                f'{len(missing)} required rig.npz files missing under '
                f'{self.rigging_result_path}:\n  {preview}{more}'
            )

    # -- iteration -------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        # In gb mode the rig is never consumed; skip loading so the run doesn't
        # depend on rig.npz files being present.
        rigging_init = load_rigging(item.rig_path) if self.mode == 'skeleton' else None
        sample = {
            'item':         item,
            'rigging_init': rigging_init,
            'mesh_init':    load_frame(self.hdf5_path, item.hdf5_key_src, 0),
            'target_frame': load_frame(self.hdf5_path, item.hdf5_key_tgt, item.frame_tgt),
            'faces':        load_faces(self.hdf5_path, item.hdf5_key_tgt),
        }
        if self.mode == 'gb':
            sample['gb_init'] = load_gb(self.gb_hdf5_path, item.hdf5_key_src)
        return sample
