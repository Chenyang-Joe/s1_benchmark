"""Benchmark orchestrator: per-motion + cross-motion frame-pair fits.

Runs both pair_kinds in one call and writes a single JSON containing the four
summary numbers (per_motion_cd1/2, cross_motion_cd1/2) plus per-pair detail.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .dataset import Dataset
from .gb_optimizer import fit_gb_sequence
from .metrics import chamfer_l1, chamfer_l2
from .optimizer import fit_sequence
from .viz import write_pair_glb


class Benchmark:
    """End-to-end frame-pair rigging benchmark.

    Runs `per_motion` then `cross_motion` and aggregates 4 summary numbers:
        per_motion_cd1, per_motion_cd2, cross_motion_cd1, cross_motion_cd2
    Each summary is the arithmetic mean over all (n_animals * n_samples_per_animal)
    fits in that pair_kind.

    `limit=K` (default None = run everything) caps both fits and vis writes
    to the first K pairs of each pair_kind — useful for quick smoke runs.

    When `save_vis=True`, a static side-by-side rest / target / fitted GLB is
    written for every pair that runs to:
        <vis_dir>/<pair_kind>__<animal>__src-<motion_src>__tgt-<motion_tgt>__frame-<N>.glb
    """

    def __init__(
        self,
        hdf5_path:           str,
        rigging_result_path: str,
        manifest_path:       str,
        save_path:           str,
        *,
        mode:           str   = 'skeleton',
        gb_hdf5_path:   str | None = None,
        n_iters:        int   = 500,
        lr:             float = 1e-2,
        device:         str   = 'cuda',
        save_vis:       bool  = False,
        vis_dir:        str | None = None,
        limit:          int | None = None,
    ):
        if mode not in ('skeleton', 'gb'):
            raise ValueError(f"mode must be 'skeleton' or 'gb', got {mode!r}")

        self.hdf5_path           = hdf5_path
        self.rigging_result_path = rigging_result_path
        self.manifest_path       = manifest_path
        self.save_path           = save_path
        self.mode                = mode
        self.gb_hdf5_path        = gb_hdf5_path
        self.n_iters             = n_iters
        self.lr                  = lr
        self.device              = device
        self.save_vis            = save_vis
        self.vis_dir             = Path(vis_dir) if vis_dir is not None else None
        self.limit               = limit
        if save_vis and self.vis_dir is None:
            raise ValueError("save_vis=True requires vis_dir to be set")

    def run_benchmark(self) -> dict:
        results: dict[str, dict] = {}
        for pair_kind in ('per_motion', 'cross_motion'):
            results[pair_kind] = self._run_one(pair_kind)

        out = {
            'config': {
                'mode':          self.mode,
                'manifest_path': str(self.manifest_path),
                'n_iters':       self.n_iters,
                'lr':            self.lr,
            },
            'summary': {
                'per_motion_cd1':   results['per_motion']['cd1_mean'],
                'per_motion_cd2':   results['per_motion']['cd2_mean'],
                'cross_motion_cd1': results['cross_motion']['cd1_mean'],
                'cross_motion_cd2': results['cross_motion']['cd2_mean'],
            },
            'per_pair': {
                'per_motion':   results['per_motion']['per_pair'],
                'cross_motion': results['cross_motion']['per_pair'],
            },
        }
        self._save(out)
        self._print(out)
        return out

    # -- per-pair_kind loop ----------------------------------------------------

    def _run_one(self, pair_kind: str) -> dict:
        data = Dataset(
            self.hdf5_path, self.rigging_result_path, self.manifest_path,
            gb_hdf5_path = self.gb_hdf5_path,
            mode         = self.mode,
            pair_kind    = pair_kind,
        )

        cd1_all: list[float] = []
        cd2_all: list[float] = []
        per_pair_log: list[dict] = []

        n_to_run = min(self.limit, len(data)) if self.limit else len(data)
        items = (data[i] for i in range(n_to_run))

        for sample in tqdm(items, desc=f'[{self.mode}/{pair_kind}]', total=n_to_run):
            item  = sample['item']
            v0    = sample['mesh_init']
            tgt   = sample['target_frame'][None]    # (1, V, 3)
            faces = sample['faces']

            if self.mode == 'skeleton':
                seq_fitted, _, joints_seq = fit_sequence(
                    sample['rigging_init'], tgt, v0=v0,
                    n_iters=self.n_iters, lr=self.lr, device=self.device,
                    verbose=False,
                )
                gb_seq = None
            else:  # 'gb'
                seq_fitted, _, gb_seq = fit_gb_sequence(
                    sample['gb_init'], v0, faces, tgt,
                    n_iters=self.n_iters, lr=self.lr, device=self.device,
                    verbose=False,
                )
                joints_seq = None

            cd1 = float(chamfer_l1(seq_fitted, tgt).mean())
            cd2 = float(chamfer_l2(seq_fitted, tgt).mean())
            cd1_all.append(cd1)
            cd2_all.append(cd2)
            per_pair_log.append({
                'animal':     item.animal,
                'motion_src': item.motion_src,
                'motion_tgt': item.motion_tgt,
                'frame_tgt':  item.frame_tgt,
                'cd1':        cd1,
                'cd2':        cd2,
            })

            if self.save_vis:
                self._write_vis(sample, seq_fitted, joints_seq, gb_seq)

        return {
            'cd1_mean': float(np.mean(cd1_all)) if cd1_all else float('nan'),
            'cd2_mean': float(np.mean(cd2_all)) if cd2_all else float('nan'),
            'per_pair': per_pair_log,
        }

    # -- optional vis ----------------------------------------------------------

    def _write_vis(
        self,
        sample:     dict,
        seq_fitted: np.ndarray,                         # (1, V, 3)
        joints_seq: np.ndarray | None,                  # (1, J, 3) for skeleton mode
        gb_seq:     dict | None,                        # gb_seq dict for gb mode
    ) -> None:
        item = sample['item']
        fname = (
            f'{item.pair_kind}__{item.animal}'
            f'__src-{item.motion_src}'
            f'__tgt-{item.motion_tgt}'
            f'__frame-{item.frame_tgt}.glb'
        )
        save_path = self.vis_dir / fname

        kwargs: dict = {}
        if joints_seq is not None:
            kwargs['rest_joints']   = sample['rigging_init'].joints
            kwargs['fitted_joints'] = joints_seq[0]
            kwargs['rigging']       = sample['rigging_init']
        elif gb_seq is not None:
            kwargs['rest_gb'] = {
                'center':      sample['gb_init'].center,
                'scaling':     sample['gb_init'].scaling,
                'orientation': sample['gb_init'].orientation,
            }
            kwargs['fitted_gb'] = {
                'center':      gb_seq['center'][0],
                'scaling':     gb_seq['scaling'][0],
                'orientation': gb_seq['orientation'][0],
            }

        write_pair_glb(
            rest_verts   = sample['mesh_init'],
            target_verts = sample['target_frame'],
            fitted_verts = seq_fitted[0],
            faces        = sample['faces'],
            save_path    = save_path,
            **kwargs,
        )

    # -- output ----------------------------------------------------------------

    def _save(self, out: dict) -> None:
        path = Path(self.save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2))
        print(f'wrote {path}')

    def _print(self, out: dict) -> None:
        s = out['summary']
        n = len(out['per_pair']['per_motion'])
        print('=' * 64)
        print(f"{'mode':<24} {self.mode}")
        print(f"{'manifest':<24} {Path(self.manifest_path).name}")
        print(f"{'pairs / kind':<24} {n}")
        print('-' * 64)
        print(f"{'per_motion_cd1':<24} {s['per_motion_cd1']:.6f}")
        print(f"{'per_motion_cd2':<24} {s['per_motion_cd2']:.6f}")
        print(f"{'cross_motion_cd1':<24} {s['cross_motion_cd1']:.6f}")
        print(f"{'cross_motion_cd2':<24} {s['cross_motion_cd2']:.6f}")
        print('=' * 64)
