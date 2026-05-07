"""Evaluate directly-generated GB poses on the manifest (NO optimization).

The optimizer-based benchmark (src/benchmark.py + run_bone.py) takes the rest
GB (frame 0) as init and runs Adam for 500 iters per pair. This script
instead reads the pose GB the model already emitted at the target frame and
applies it as-is to the rest mesh — pure forward deformation, no fitting —
so the metrics measure the raw quality of the generated GB sequences.

For each manifest pair:
  rest_gb = load_gb_at_frame(gb_hdf5, motion_src, frame=0)
  pose_gb = load_gb_at_frame(gb_hdf5, motion_tgt, frame=frame_tgt)
  v0      = load_frame(dt4d_hdf5, motion_src, 0)              # rest mesh
  target  = load_frame(dt4d_hdf5, motion_tgt, frame_tgt)
  fitted  = deformation_std(v0, rest_gb, pose_gb)
  cd1, cd2 = chamfer(fitted, target)

Reused modules:
  - src.gb_optimizer.deformation_std         (rigid-blend deform)
  - src.gb_optimizer.get_gaussian_bone_weight (skinning weight)
  - src.gb_optimizer._compute_topology_weight_kring (k-ring topology mask)
  - src.metrics.chamfer_l1 / chamfer_l2
  - src.dataset.load_frame / load_faces / GBRigging

Output: results/<trial>/gb_direct/pair_metrics.json (same schema as
benchmark.py's pair_metrics.json so existing analysis scripts apply).

Usage:
    python scripts/eval_gb_direct.py
    python scripts/eval_gb_direct.py --limit 5            # smoke run
    python scripts/eval_gb_direct.py \\
        --manifest data/pair_manifests/n25_k40_seed0.json \\
        --gb_hdf5  /home/ubuntu/data/CMapdata/AMData/gen_result/s1/dt4d_no_r/gb.hdf5 \\
        --save_path results/gb_dt4d_no_r__n25_k40/gb_direct/pair_metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import GBRigging, load_faces, load_frame                 # noqa: E402
from src.gb_optimizer import (                                            # noqa: E402
    _compute_topology_weight_kring,
    deformation_std,
    get_gaussian_bone_weight,
)
from src.metrics import chamfer_l1, chamfer_l2                            # noqa: E402


# --------------------------------------------------------------------------
# Per-frame GB loader (extends src.dataset.load_gb which only reads frame 0).
# Keep the denorm chain identical: [0,1] -> [-1,1] -> scale + per-frame
# translation -> y-up un-swap (positions get a sign flip on the new z, sigma
# does not, quaternion gets multiplied by q_unswap = (cos45, -sin45, 0, 0)).
# --------------------------------------------------------------------------


_INV_SQRT2 = np.float32(1.0 / np.sqrt(2.0))


def load_gb_at_frame(gb_hdf5_path: str, hdf5_key: str, frame_idx: int) -> GBRigging:
    with h5py.File(gb_hdf5_path, 'r') as f:
        g = f[hdf5_key]
        n_frames = int(g['center'].shape[0])
        if not 0 <= frame_idx < n_frames:
            raise IndexError(
                f'frame {frame_idx} out of range [0, {n_frames}) for {hdf5_key}'
            )
        center  = g['center'][frame_idx].astype(np.float32)        # (S, 3) in [0, 1]
        scaling = g['scaling'][frame_idx].astype(np.float32)       # (S, 3)
        orient  = g['orientation'][frame_idx].astype(np.float32)   # (S, 4) (w,x,y,z)
        scale   = float(g['reverse_transform/global'][0, 0, 0])
        t_f     = g['reverse_transform/frames'][frame_idx, 3, :3].astype(np.float32)

    c_norm = 2.0 * center - 1.0
    c_swap = c_norm * scale + t_f
    s_swap = scaling * scale

    c_world = np.stack([c_swap[:, 0], -c_swap[:, 2], c_swap[:, 1]], axis=-1)
    s_world = np.stack([s_swap[:, 0],  s_swap[:, 2], s_swap[:, 1]], axis=-1)

    qu_w, qu_x = _INV_SQRT2, -_INV_SQRT2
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


# --------------------------------------------------------------------------
# Rest-state cache.  For every (animal, motion_src) we need (v0, c0, q0, w).
# Computing w requires `_compute_topology_weight_kring`, which is a k-ring
# BFS — the slowest single step in this script. Many manifest pairs share a
# motion_src, so caching gives a big speedup at modest GPU memory cost.
# --------------------------------------------------------------------------


class RestCache:
    def __init__(self, hdf5_path: str, gb_hdf5_path: str, device: str):
        self.hdf5_path     = hdf5_path
        self.gb_hdf5_path  = gb_hdf5_path
        self.device        = device
        self._store: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get(self, animal: str, motion_src: str):
        key = f'{animal}/{motion_src}'
        cached = self._store.get(key)
        if cached is not None:
            return cached

        v0    = load_frame(self.hdf5_path, key, 0)
        faces = load_faces(self.hdf5_path, key)
        gb_r  = load_gb_at_frame(self.gb_hdf5_path, key, 0)

        v0_t    = torch.tensor(v0,             device=self.device, dtype=torch.float32)
        faces_t = torch.tensor(faces,          device=self.device, dtype=torch.long)
        c0_t    = torch.tensor(gb_r.center,    device=self.device, dtype=torch.float32)
        s0_t    = torch.tensor(gb_r.scaling,   device=self.device, dtype=torch.float32)
        q0_t    = torch.tensor(gb_r.orientation, device=self.device, dtype=torch.float32)

        with torch.no_grad():
            tw = _compute_topology_weight_kring(v0_t, faces_t, c0_t)
            w  = get_gaussian_bone_weight(v0_t, c0_t, s0_t, q0_t, tw)

        out = (v0_t, c0_t, q0_t, w)
        self._store[key] = out
        return out

    def __len__(self) -> int:
        return len(self._store)


# --------------------------------------------------------------------------
# Per-pair eval.
# --------------------------------------------------------------------------


def _eval_pair(
    cache:        RestCache,
    gb_hdf5_path: str,
    hdf5_path:    str,
    animal:       str,
    motion_src:   str,
    motion_tgt:   str,
    frame_tgt:    int,
    device:       str,
) -> tuple[float, float]:
    v0_t, c0_t, q0_t, w = cache.get(animal, motion_src)

    pose_key = f'{animal}/{motion_tgt}'
    gb_pose  = load_gb_at_frame(gb_hdf5_path, pose_key, frame_tgt)
    c1_t = torch.tensor(gb_pose.center,      device=device, dtype=torch.float32)
    q1_t = torch.tensor(gb_pose.orientation, device=device, dtype=torch.float32)

    with torch.no_grad():
        deformed = deformation_std(v0_t, c0_t, q0_t, c1_t, q1_t, w)
    deformed_np = deformed.cpu().numpy()

    target = load_frame(hdf5_path, pose_key, frame_tgt)

    cd1 = float(chamfer_l1(deformed_np[None], target[None]).mean())
    cd2 = float(chamfer_l2(deformed_np[None], target[None]).mean())
    return cd1, cd2


# --------------------------------------------------------------------------
# CLI driver.
# --------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        '--manifest', type=Path,
        default=Path('data/pair_manifests/n25_k40_seed0.json'),
    )
    p.add_argument(
        '--hdf5', type=str,
        default='/home/ubuntu/data/CMapdata/AMData/mesh_animation_dataset/dt4d.hdf5',
    )
    p.add_argument(
        '--gb_hdf5', type=str,
        default='/home/ubuntu/data/CMapdata/AMData/gen_result/s1/dt4d_no_r/gb.hdf5',
    )
    p.add_argument(
        '--save_path', type=Path,
        default=Path('results/gb_dt4d_no_r__n25_k40/gb_direct/pair_metrics.json'),
    )
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--limit',  type=int, default=None,
                   help='cap fits per pair_kind (None = run all)')
    args = p.parse_args()

    if not args.manifest.exists():
        sys.exit(f'manifest not found: {args.manifest}')

    manifest = json.loads(args.manifest.read_text())
    cache    = RestCache(args.hdf5, args.gb_hdf5, args.device)

    out = {
        'config': {
            'mode':          'gb_direct',
            'manifest_path': str(args.manifest),
            'hdf5':          args.hdf5,
            'gb_hdf5':       args.gb_hdf5,
        },
        'summary':  {},
        'per_pair': {},
    }

    for kind in ('per_motion', 'cross_motion'):
        entries = manifest[kind]
        if args.limit is not None:
            entries = entries[:args.limit]

        cd1s: list[float] = []
        cd2s: list[float] = []
        per_pair: list[dict] = []
        for e in tqdm(entries, desc=f'[gb_direct/{kind}]'):
            cd1, cd2 = _eval_pair(
                cache, args.gb_hdf5, args.hdf5,
                e['animal'], e['motion_src'], e['motion_tgt'], int(e['frame_tgt']),
                args.device,
            )
            cd1s.append(cd1)
            cd2s.append(cd2)
            per_pair.append({
                'animal':     e['animal'],
                'motion_src': e['motion_src'],
                'motion_tgt': e['motion_tgt'],
                'frame_tgt':  int(e['frame_tgt']),
                'cd1':        cd1,
                'cd2':        cd2,
            })

        out['per_pair'][kind] = per_pair
        out['summary'][f'{kind}_cd1'] = float(np.mean(cd1s)) if cd1s else float('nan')
        out['summary'][f'{kind}_cd2'] = float(np.mean(cd2s)) if cd2s else float('nan')

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    args.save_path.write_text(json.dumps(out, indent=2))

    print()
    print(f'wrote {args.save_path}')
    print(f'cache hits: {len(cache)} unique (animal, motion_src) keys')
    print('=' * 64)
    for k, v in out['summary'].items():
        print(f'  {k:<24} {v:.6f}')
    print('=' * 64)


if __name__ == '__main__':
    main()
