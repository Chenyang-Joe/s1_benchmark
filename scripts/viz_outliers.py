"""Re-run + visualize the worst-fit pairs from a pair_metrics.json.

Picks every pair with cd2 above a threshold (per pair_kind), builds a tiny
manifest holding just those pairs, then runs Benchmark on it with
save_vis=True. Writes one side-by-side rest/target/fitted GLB per pair so
the catastrophic failures can be inspected by eye.

Defaults match the gb run produced by run_bone.py (mode='gb', dt4d hdf5,
no_r gb.hdf5). Override via flags for other trials.

Usage:
    python scripts/viz_outliers.py
    python scripts/viz_outliers.py --threshold 1.0
    python scripts/viz_outliers.py \\
        --metrics results/gb_dt4d_no_r__n25_k40/gb/pair_metrics.json \\
        --threshold 0.5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow `python scripts/viz_outliers.py` from repo root without PYTHONPATH set.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmark import Benchmark   # noqa: E402


def _select_outliers(per_pair: list[dict], threshold: float) -> list[dict]:
    """Keep entries with cd2 > threshold, sorted worst-first."""
    bad = [e for e in per_pair if e['cd2'] > threshold]
    bad.sort(key=lambda e: -e['cd2'])
    return bad


def _to_manifest_entry(e: dict) -> dict:
    """Drop the cd1/cd2 fields so the entry matches manifest schema."""
    return {
        'animal':     e['animal'],
        'motion_src': e['motion_src'],
        'motion_tgt': e['motion_tgt'],
        'frame_tgt':  int(e['frame_tgt']),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        '--metrics', type=Path,
        default=Path('results/gb_dt4d_no_r__n25_k40/gb/pair_metrics.json'),
        help='pair_metrics.json from a previous run',
    )
    p.add_argument('--threshold', type=float, default=1.0,
                   help='cd2 > threshold counts as an outlier (default: 1.0)')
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
        help='unused in gb mode but Dataset accepts the arg',
    )
    p.add_argument('--n_iters', type=int, default=500)
    p.add_argument('--lr',      type=float, default=1e-2)
    p.add_argument('--device',  type=str, default='cuda')
    p.add_argument('--trial_suffix', type=str, default='outliers')
    args = p.parse_args()

    if not args.metrics.exists():
        sys.exit(f'metrics not found: {args.metrics}')

    metrics = json.loads(args.metrics.read_text())
    bad_pm = _select_outliers(metrics['per_pair']['per_motion'],   args.threshold)
    bad_cm = _select_outliers(metrics['per_pair']['cross_motion'], args.threshold)
    print(f'outliers (cd2 > {args.threshold}):'
          f'  per_motion={len(bad_pm)}  cross_motion={len(bad_cm)}')
    if not (bad_pm or bad_cm):
        sys.exit('no outliers above threshold; nothing to do')

    print('worst per_motion:')
    for e in bad_pm[:5]:
        print(f"  {e['animal']:<14} {e['motion_src']:<28} -> {e['motion_tgt']:<28} "
              f"frame {e['frame_tgt']:>4}   cd1={e['cd1']:.3f}  cd2={e['cd2']:.3f}")
    print('worst cross_motion:')
    for e in bad_cm[:5]:
        print(f"  {e['animal']:<14} {e['motion_src']:<28} -> {e['motion_tgt']:<28} "
              f"frame {e['frame_tgt']:>4}   cd1={e['cd1']:.3f}  cd2={e['cd2']:.3f}")

    # Trial name & paths derive from the source metrics dir.
    src_trial = args.metrics.parent.parent.name        # e.g. gb_dt4d_no_r__n25_k40
    out_trial = f'{src_trial}__{args.trial_suffix}'

    manifest = {
        'config': {
            'source_metrics': str(args.metrics),
            'threshold':      args.threshold,
            'split':          metrics.get('config', {}).get('split', 'val'),
        },
        'per_motion':   [_to_manifest_entry(e) for e in bad_pm],
        'cross_motion': [_to_manifest_entry(e) for e in bad_cm],
    }
    manifest_path = Path('tmp/outlier_manifests') / f'{out_trial}.json'
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'wrote outlier manifest -> {manifest_path}')

    save_path = f'results/{out_trial}/gb/pair_metrics.json'
    vis_dir   = f'results/{out_trial}/gb/vis'

    print(f'running Benchmark with save_vis=True -> {vis_dir}/')
    Benchmark(
        hdf5_path           = args.hdf5,
        rigging_result_path = args.rigging_dir,
        manifest_path       = str(manifest_path),
        save_path           = save_path,
        mode                = 'gb',
        gb_hdf5_path        = args.gb_hdf5,
        n_iters             = args.n_iters,
        lr                  = args.lr,
        device              = args.device,
        save_vis            = True,
        vis_dir             = vis_dir,
        limit               = None,
    ).run_benchmark()

    glbs = sorted(Path(vis_dir).glob('*.glb'))
    print(f'\nwrote {len(glbs)} GLBs to {vis_dir}/')
    for g in glbs:
        print(f'  {g.name}')


if __name__ == '__main__':
    main()
