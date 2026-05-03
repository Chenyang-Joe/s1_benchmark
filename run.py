from src.benchmark import Benchmark


if __name__ == '__main__':
    # ---- mode ----
    mode = 'skeleton'                                  # 'skeleton' | 'gb'

    # ---- data ----
    hdf5_path           = '/home/ubuntu/data/CMapdata/AMData/mesh_animation_dataset/dt4d.hdf5'
    rigging_result_path = '/home/ubuntu/project/AMCode/s1_benchmark/data/rigs'
    gb_hdf5_path        = '/home/ubuntu/data/CMapdata/AMData/gen_result/dt4d_120_gen_exp/gb_caption.hdf5'

    # ---- optimization ----
    n_iters = 500
    lr      = 1e-2
    device  = 'cuda'

    # ---- switches ----
    plot_loss     = True                         # save per-seq loss-curve PNGs + print checkpoints
    viz_glb       = True                         # save per-seq animated GLBs of fitted mesh
    save_history  = True                         # dump per-frame per-iter losses + rig state (.npz)
    viz_fps       = 30.0

    # ---- output (per-mode dirs so skeleton and gb runs don't overwrite each other) ----
    trial_name    = 'trial_1'  # used in loss plot titles and history .npz filenames
    save_path     = f'results/{trial_name}/{mode}/metrics.json'
    loss_plot_dir = f'results/{trial_name}/{mode}/loss_curves'
    viz_dir       = f'results/{trial_name}/{mode}/viz'
    history_dir   = f'results/{trial_name}/{mode}/history'

    benchmarker = Benchmark(
        hdf5_path, rigging_result_path, save_path,
        mode          = mode,
        gb_hdf5_path  = gb_hdf5_path,
        n_iters       = n_iters,
        lr            = lr,
        device        = device,
        plot_loss     = plot_loss,
        loss_plot_dir = loss_plot_dir,
        viz_glb       = viz_glb,
        viz_dir       = viz_dir,
        viz_fps       = viz_fps,
        save_history  = save_history,
        history_dir   = history_dir,
    )
    benchmarker.run_benchmark()
