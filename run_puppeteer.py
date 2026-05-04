from src.benchmark import Benchmark


if __name__ == '__main__':
    # ---- mode ----
    mode = 'skeleton'                                  # 'skeleton' | 'gb'

    # ---- data ----
    hdf5_path           = '/local_data/sz4968/dt4d/dt4d.hdf5'
    rigging_result_path = '/local_data/sz4968/puppetear_on_dt4d/results/puppeteer_rig'
    gb_hdf5_path        = None

    # ---- pair manifest (generate via scripts/build_pair_manifest.py first) ----
    manifest_path = 'data/pair_manifests/n25_k40_seed0.json'

    # ---- optimization ----
    n_iters = 500
    lr      = 1e-2
    device  = 'cuda'

    # ---- output ----
    trial_name = 'puppeteer__n25_k40'
    save_path  = f'results/{trial_name}/{mode}/pair_metrics.json'

    # ---- vis ----
    save_vis = False
    vis_dir  = f'results/{trial_name}/{mode}/vis'

    # ---- cap fits per pair_kind (None = run all) ----
    limit = None    # e.g. 5 for a quick smoke run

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
