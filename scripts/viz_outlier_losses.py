"""Plot per-iteration loss curves for the outlier pairs.

`fit_gb_sequence` returns a `losses_all` array of shape (T, n_iters) but
benchmark.py discards it, so the curves can't be reconstructed from a
finished pair_metrics.json. This script re-runs the fit for each pair in a
manifest (typically the outlier sub-manifest emitted by viz_outliers.py),
captures the per-iteration loss, and writes:

    results/<trial>/gb/loss_curves.png    # one subplot per pair, log-y
    results/<trial>/gb/loss_summary.csv   # first / min / final loss per pair

Failure-mode reading guide:
  - flat-high curve              -> optimizer never moved (init too far / bad scale)
  - decreasing then plateauing high -> stuck in a poor local min
  - clean exponential decay      -> not actually a hard pair, blame is elsewhere

Usage:
    python scripts/viz_outlier_losses.py
    python scripts/viz_outlier_losses.py \\
        --manifest tmp/outlier_manifests/gb_dt4d_no_r__n25_k40__outliers.json
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Allow `python scripts/viz_outlier_losses.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib                       # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt         # noqa: E402
import numpy as np                      # noqa: E402

from src.dataset import Dataset                # noqa: E402
from src.gb_optimizer import fit_gb_sequence   # noqa: E402


def _fit_one(sample: dict, n_iters: int, lr: float, device: str) -> np.ndarray:
    """Run fit_gb_sequence on a single pair, return its (n_iters,) loss curve."""
    tgt = sample['target_frame'][None]                       # (1, V, 3)
    _, losses_all, _ = fit_gb_sequence(
        sample['gb_init'],
        sample['mesh_init'],
        sample['faces'],
        tgt,
        n_iters=n_iters, lr=lr, device=device, verbose=False,
    )
    curve = losses_all[0]
    if np.any(np.isnan(curve)):
        # Defensive: rest-pose-equality skip would NaN row 0; never fires for
        # our manifest (per_motion uses frame >= 1, cross_motion uses a
        # different sequence entirely).
        curve = np.full(n_iters, np.nan, dtype=np.float32)
    return curve


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        '--manifest', type=Path,
        default=Path('tmp/outlier_manifests/gb_dt4d_no_r__n25_k40__outliers.json'),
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
        '--rigging_dir', type=str,
        default='/home/ubuntu/project/AMCode/s1_benchmark_perframe/data/rigs',
    )
    p.add_argument('--n_iters', type=int, default=500)
    p.add_argument('--lr',      type=float, default=1e-2)
    p.add_argument('--device',  type=str, default='cuda')
    p.add_argument('--out_dir', type=Path, default=None,
                   help='default: results/<manifest-stem>/gb/')
    args = p.parse_args()

    if not args.manifest.exists():
        sys.exit(f'manifest not found: {args.manifest}')

    if args.out_dir is None:
        args.out_dir = Path('results') / args.manifest.stem / 'gb'
    args.out_dir.mkdir(parents=True, exist_ok=True)

    by_kind: dict[str, list[tuple[dict, np.ndarray]]] = {}
    for kind in ('per_motion', 'cross_motion'):
        ds = Dataset(
            args.hdf5, args.rigging_dir, str(args.manifest),
            gb_hdf5_path=args.gb_hdf5, mode='gb', pair_kind=kind,
        )
        rows: list[tuple[dict, np.ndarray]] = []
        print(f'\n[{kind}] {len(ds)} pairs')
        for i in range(len(ds)):
            sample = ds[i]
            item = sample['item']
            curve = _fit_one(sample, args.n_iters, args.lr, args.device)
            rows.append((
                {
                    'animal':     item.animal,
                    'motion_src': item.motion_src,
                    'motion_tgt': item.motion_tgt,
                    'frame_tgt':  int(item.frame_tgt),
                },
                curve,
            ))
            print(f'  {item.animal}/{item.motion_src} -> '
                  f'{item.motion_tgt}@{item.frame_tgt:>4}: '
                  f'first={curve[0]:.4e} min={float(np.nanmin(curve)):.4e} '
                  f'final={curve[-1]:.4e}')
        by_kind[kind] = rows

    n_pm = len(by_kind['per_motion'])
    n_cm = len(by_kind['cross_motion'])
    n_rows = max(n_pm, n_cm)
    if n_rows == 0:
        sys.exit('no entries in manifest; nothing to plot')

    fig_w = 12
    fig_h = max(2.0 * n_rows, 4.0)
    fig, axes = plt.subplots(n_rows, 2, figsize=(fig_w, fig_h), squeeze=False)
    xs = np.arange(1, args.n_iters + 1)
    color = {'per_motion': 'tab:blue', 'cross_motion': 'tab:red'}

    for col, kind in enumerate(('per_motion', 'cross_motion')):
        rows = by_kind[kind]
        for r in range(n_rows):
            ax = axes[r][col]
            if r < len(rows):
                meta, curve = rows[r]
                ax.plot(xs, curve, color=color[kind], linewidth=1.2)
                ax.set_yscale('log')
                ax.grid(True, which='both', alpha=0.3)
                final = float(curve[-1])
                ax.set_title(
                    f"[{kind}] {meta['animal']}/{meta['motion_src']}"
                    f" -> {meta['motion_tgt']}@{meta['frame_tgt']}"
                    f"  final={final:.2e}",
                    fontsize=8,
                )
                if r == n_rows - 1:
                    ax.set_xlabel('iter')
                if col == 0:
                    ax.set_ylabel('loss (MSE)')
            else:
                ax.axis('off')

    fig.suptitle(
        f'Outlier loss curves  (n_iters={args.n_iters}, lr={args.lr})',
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    png_path = args.out_dir / 'loss_curves.png'
    fig.savefig(png_path, dpi=110)
    plt.close(fig)
    print(f'\nwrote {png_path}')

    csv_path = args.out_dir / 'loss_summary.csv'
    with csv_path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'pair_kind', 'animal', 'motion_src', 'motion_tgt', 'frame_tgt',
            'first_loss', 'min_loss', 'final_loss',
        ])
        for kind, rows in by_kind.items():
            for meta, curve in rows:
                first = float(curve[0])
                mn    = float(np.nanmin(curve))
                fin   = float(curve[-1])
                w.writerow([
                    kind, meta['animal'], meta['motion_src'], meta['motion_tgt'],
                    meta['frame_tgt'],
                    f'{first:.6e}', f'{mn:.6e}', f'{fin:.6e}',
                ])
    print(f'wrote {csv_path}')


if __name__ == '__main__':
    main()
