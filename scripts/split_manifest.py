"""Split a pair manifest into N round-robin shards.

Round-robin (entry i goes to shard `i % N`) is preferred over contiguous
slicing because the source manifest is grouped by animal — contiguous slices
would put a few animals on each shard, while round-robin gives every shard a
balanced cross-section of all 25 animals so per-shard summary numbers end up
comparable.

Each shard JSON has the same top-level shape as the input plus
`config.shard` / `config.n_shards` for traceability.

Usage:
    python scripts/split_manifest.py \\
        --manifest data/pair_manifests/n25_k40_seed0.json \\
        --n_shards 4 \\
        --out_dir  tmp/shards/gb_dt4d_no_r__n25_k40
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def split(manifest: dict, n_shards: int) -> list[dict]:
    """Round-robin split per pair_kind. Returns N shard dicts."""
    if n_shards < 1:
        raise ValueError(f'n_shards must be >= 1, got {n_shards}')
    base_config = manifest.get('config', {})
    shards: list[dict] = []
    for i in range(n_shards):
        shard = {
            'config':       {**base_config, 'shard': i, 'n_shards': n_shards},
            'per_motion':   manifest['per_motion'][i::n_shards],
            'cross_motion': manifest['cross_motion'][i::n_shards],
        }
        shards.append(shard)
    return shards


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--n_shards', type=int, required=True)
    p.add_argument('--out_dir',  type=Path, required=True)
    args = p.parse_args()

    if not args.manifest.exists():
        raise SystemExit(f'manifest not found: {args.manifest}')

    manifest = json.loads(args.manifest.read_text())
    shards = split(manifest, args.n_shards)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i, shard in enumerate(shards):
        out = args.out_dir / f'shard_{i}.json'
        out.write_text(json.dumps(shard, indent=2))
        print(f'  shard {i}: {len(shard["per_motion"])} per_motion + '
              f'{len(shard["cross_motion"])} cross_motion -> {out}')


if __name__ == '__main__':
    main()
