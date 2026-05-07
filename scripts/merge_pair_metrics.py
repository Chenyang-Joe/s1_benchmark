"""Merge N shard pair_metrics.json files into a single consolidated JSON.

Summary is recomputed as the mean across all per_pair entries (NOT a mean of
shard means), so the result is identical to a single-process run on the same
manifest regardless of shard count or balance.

Usage:
    python scripts/merge_pair_metrics.py \\
        results/<trial>__shard0/gb/pair_metrics.json \\
        results/<trial>__shard1/gb/pair_metrics.json \\
        ... \\
        --output results/<trial>/gb/pair_metrics.json \\
        [--source_manifest data/pair_manifests/n25_k40_seed0.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def _avg(entries: list[dict], key: str) -> float:
    return float(mean(e[key] for e in entries)) if entries else float('nan')


def merge(shard_paths: list[Path], source_manifest: str | None = None) -> dict:
    per_motion_all:   list[dict] = []
    cross_motion_all: list[dict] = []
    base_config: dict | None = None

    for p in shard_paths:
        if not p.exists():
            raise SystemExit(f'shard metrics not found: {p}')
        d = json.loads(p.read_text())
        if base_config is None:
            base_config = dict(d.get('config', {}))
        per_motion_all.extend(d['per_pair']['per_motion'])
        cross_motion_all.extend(d['per_pair']['cross_motion'])

    if base_config is None:
        base_config = {}
    base_config.pop('shard', None)
    base_config.pop('n_shards', None)
    if source_manifest is not None:
        base_config['manifest_path'] = source_manifest
    base_config['n_shards_merged'] = len(shard_paths)

    return {
        'config':  base_config,
        'summary': {
            'per_motion_cd1':   _avg(per_motion_all,   'cd1'),
            'per_motion_cd2':   _avg(per_motion_all,   'cd2'),
            'cross_motion_cd1': _avg(cross_motion_all, 'cd1'),
            'cross_motion_cd2': _avg(cross_motion_all, 'cd2'),
        },
        'per_pair': {
            'per_motion':   per_motion_all,
            'cross_motion': cross_motion_all,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('shards', nargs='+', type=Path,
                   help='shard pair_metrics.json files')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source_manifest', type=str, default=None,
                   help='original (un-sharded) manifest path; recorded in merged config')
    args = p.parse_args()

    out = merge(args.shards, source_manifest=args.source_manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))

    n_pm = len(out['per_pair']['per_motion'])
    n_cm = len(out['per_pair']['cross_motion'])
    print(f'merged {len(args.shards)} shards -> {args.output}')
    print(f'  total: {n_pm} per_motion + {n_cm} cross_motion')
    print(f'  summary: {json.dumps(out["summary"], indent=2)}')


if __name__ == '__main__':
    main()
