"""Run frame-pair benchmark in 'gb' mode against a Gaussian-Bone hdf5.

Mirrors run.py but flips mode='gb' and points gb_hdf5_path at a generated GB
output. In gb mode the rigging_result_path / rig.npz files are not used by
the optimizer (gb_optimizer.py works directly off the GB params); they are
only consulted by viz overlays.

Env overrides (used by scripts/run_bone_multi.sh for multi-GPU sharding;
unset means "use the defaults below" so single-GPU `python run_bone.py`
keeps working unchanged):
    MANIFEST_PATH   manifest file to evaluate
    TRIAL_NAME      output trial name (drives save_path / vis_dir)
    LIMIT           cap fits per pair_kind ('' or 'None' = run all)
"""
import os

from src.benchmark import Benchmark


def _parse_limit(raw: str | None) -> int | None:
    if raw is None or raw.strip() in ('', 'None', 'none', 'null'):
        return None
    return int(raw)


if __name__ == '__main__':
    # ---- mode ----
    mode = 'gb'

    # ---- data ----
    hdf5_path           = '/home/ubuntu/data/CMapdata/AMData/mesh_animation_dataset/dt4d.hdf5'
    rigging_result_path = '/home/ubuntu/project/AMCode/s1_benchmark_perframe/data/rigs'  # unused in gb mode (see dataset.py)
    gb_hdf5_path        = '/home/ubuntu/data/CMapdata/AMData/gen_result/s1/dt4d_no_r/gb.hdf5'

    # ---- pair manifest (same one used by skeleton runs, so results are comparable) ----
    manifest_path = os.environ.get(
        'MANIFEST_PATH',
        'data/pair_manifests/n25_k40_seed0.json',
    )

    # ---- optimization ----
    n_iters = 2000
    lr      = 1e-2
    device  = 'cuda'

    # ---- output ----
    trial_name = os.environ.get('TRIAL_NAME', 'gb_dt4d_no_r__n25_k40')
    save_path  = f'results/{trial_name}/{mode}/pair_metrics.json'

    # ---- vis ----
    save_vis = False
    vis_dir  = f'results/{trial_name}/{mode}/vis'

    # ---- cap fits per pair_kind (None = run all). Use a small int for smoke tests. ----
    limit = _parse_limit(os.environ.get('LIMIT'))

    Benchmark(
        hdf5_path, rigging_result_path, manifest_path, save_path,
        mode         = mode,
        gb_hdf5_path = gb_hdf5_path,
        n_iters      = n_iters,
        lr           = lr,
        device       = device,
        save_vis     = save_vis,
        vis_dir      = vis_dir,
        limit        = limit,
    ).run_benchmark()
