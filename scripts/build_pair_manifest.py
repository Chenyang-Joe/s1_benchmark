"""Build a pair manifest from dt4d's validation split.

Samples (motion_src, motion_tgt, frame_tgt) pairs from `data_split/val` in the
dt4d HDF5. Every rigging method that ran on the val split (UniRig and similar)
covers exactly these entries, so the resulting manifest is method-agnostic.

Usage:
    python scripts/build_pair_manifest.py \\
        --hdf5 /local_data/sz4968/dt4d/dt4d.hdf5 \\
        --n_animals 25 \\
        --n_samples_per_animal 40 \\
        --seed 0
        # → data/pair_manifests/n25_k40_seed0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np


# huskydog3T's dt4d mesh has 1 orphan vertex (not referenced by any face),
# which UniRig's Blender-based mesh import drops → V mismatch (17304 vs 17305).
# Drop the whole animal from sampling. 
SKIP_ANIMALS: frozenset = frozenset({'huskydog3T'})


def discover_val_universe(hdf5_path: str) -> dict[str, dict[str, int]]:
    """Read `data_split/val` and return {animal: {motion: frame_count}}."""
    universe: dict[str, dict[str, int]] = defaultdict(dict)
    with h5py.File(hdf5_path, 'r') as f:
        if 'data_split/val' not in f:
            sys.exit('hdf5 has no data_split/val — cannot build manifest')
        names = [n.decode('utf-8') if isinstance(n, bytes) else n
                 for n in f['data_split/val'][:]]
        for full_key in names:
            animal, motion = full_key.split('/', 1)
            universe[animal][motion] = int(f[f'{full_key}/vertices'].shape[0])
    return dict(universe)


def build_pairs(
    universe:             dict[str, dict[str, int]],
    n_animals:            int,
    n_samples_per_animal: int,
    seed:                 int,
) -> tuple[list[str], list[dict], list[dict]]:
    """Sample per_motion + cross_motion pairs. Returns (chosen_animals, per_motion, cross_motion)."""
    eligible = {a: ms for a, ms in universe.items() if len(ms) >= 2}
    if len(eligible) < n_animals:
        raise ValueError(
            f"only {len(eligible)} val animals have >=2 motions, asked for {n_animals}"
        )

    rng = np.random.default_rng(seed)
    chosen = [str(a) for a in rng.choice(sorted(eligible), n_animals, replace=False)]

    per_motion:   list[dict] = []
    cross_motion: list[dict] = []
    for animal in chosen:
        motions = sorted(eligible[animal].keys())

        # per_motion: same motion, frame_tgt in [1, T) so it isn't the rest pose
        for _ in range(n_samples_per_animal):
            motion = str(rng.choice(motions))
            T      = eligible[animal][motion]
            if T < 2:
                # dt4d shortest is 6 frames, but guard for future datasets
                motion = str(rng.choice([m for m in motions if eligible[animal][m] >= 2]))
                T      = eligible[animal][motion]
            per_motion.append({
                'animal':     animal,
                'motion_src': motion,
                'motion_tgt': motion,
                'frame_tgt':  int(rng.integers(1, T)),
            })

        # cross_motion: src != tgt, frame_tgt in [0, T_tgt)
        for _ in range(n_samples_per_animal):
            ms, mt = (str(x) for x in rng.choice(motions, 2, replace=False))
            cross_motion.append({
                'animal':     animal,
                'motion_src': ms,
                'motion_tgt': mt,
                'frame_tgt':  int(rng.integers(0, eligible[animal][mt])),
            })

    return chosen, per_motion, cross_motion


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--hdf5',                 type=Path, required=True)
    p.add_argument('--n_animals',            type=int, default=25)
    p.add_argument('--n_samples_per_animal', type=int, default=40)
    p.add_argument('--seed',                 type=int, default=0)
    p.add_argument('--output', type=Path, default=None,
                   help='Defaults to data/pair_manifests/n{N}_k{K}_seed{S}.json')
    args = p.parse_args()

    if not args.hdf5.exists():
        sys.exit(f'hdf5 not found: {args.hdf5}')

    if args.output is None:
        repo = Path(__file__).resolve().parent.parent
        args.output = repo / 'data' / 'pair_manifests' / (
            f'n{args.n_animals}_k{args.n_samples_per_animal}_seed{args.seed}.json'
        )

    print(f'reading val split from: {args.hdf5}')
    universe = discover_val_universe(str(args.hdf5))
    n_motions = sum(len(v) for v in universe.values())
    n_eligible = sum(1 for ms in universe.values() if len(ms) >= 2)
    print(f'  {len(universe)} animals, {n_motions} motions in val   '
          f'({n_eligible} animals with >=2 motions)')

    skipped = [a for a in SKIP_ANIMALS if a in universe]
    for a in skipped:
        del universe[a]
    if skipped:
        n_eligible = sum(1 for ms in universe.values() if len(ms) >= 2)
        print(f'  skipped {skipped} → {n_eligible} eligible animals remain')

    print(f'sampling: n_animals={args.n_animals}  K={args.n_samples_per_animal}  seed={args.seed}')
    chosen, per_motion, cross_motion = build_pairs(
        universe, args.n_animals, args.n_samples_per_animal, args.seed,
    )
    print(f'  chose {len(chosen)} animals, '
          f'{len(per_motion)} per_motion + {len(cross_motion)} cross_motion pairs')

    manifest = {
        'config': {
            'split':                'val',
            'n_animals':            args.n_animals,
            'n_samples_per_animal': args.n_samples_per_animal,
            'seed':                 args.seed,
            'chosen_animals':       chosen,
        },
        'per_motion':   per_motion,
        'cross_motion': cross_motion,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2))
    print(f'wrote {args.output} ({args.output.stat().st_size / 1024:.1f} KB)')


if __name__ == '__main__':
    main()
