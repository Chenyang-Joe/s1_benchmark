"""Benchmark orchestrator: rig + mesh sequence -> fitted mesh -> metrics.

Thin wrapper layer that assembles Dataset / optimizer / metrics and writes
aggregated results. Optional side-effects controlled via switches:
  - plot_loss : save per-sequence loss-curve PNGs + print checkpoint losses
  - viz_glb   : save per-sequence animated GLBs of the fitted mesh
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')   # no display; write PNGs only
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402

from .dataset import Dataset   # noqa: E402
from .gb_optimizer import fit_gb_sequence   # noqa: E402
from .metrics import chamfer_l1, chamfer_l2, l1, l2   # noqa: E402
from .optimizer import fit_sequence   # noqa: E402
from .viz import write_glb   # noqa: E402


# *wraps src/optimizer.py:fit_sequence
# (which is *ported from ref/dt4d_optimizer/optimizer/fit.py:fit_sequence)
def optimizer(
    mesh_init:    np.ndarray,   # (V, 3)    float32 — rest-pose vertices (== target frame 0)
    rigging_init,               # Rigging  — joints, weights, parents, names
    seq_target:   np.ndarray,   # (T, V, 3) float32 — target mesh sequence
    *,
    n_iters: int   = 500,
    lr:      float = 1e-2,
    device:  str   = 'cuda',
    verbose: bool  = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimize the rigging parameters to fit the target sequence.

    Returns (seq_fitted, losses_all, joints_seq):
      seq_fitted : (T, V, 3)    float32 — fitted mesh sequence
      losses_all : (T, n_iters) float32 — per-iter loss per frame (NaN on skipped)
      joints_seq : (T, J, 3)    float32 — posed joint positions per frame
    """
    return fit_sequence(
        rigging_init, seq_target, v0=mesh_init,
        n_iters=n_iters, lr=lr, device=device, verbose=verbose,
    )


# *aggregates ref/dt4d_evaluator/batch.py:_evaluate_jobs lines 86-99
def compute_metrics(seq_fitted: np.ndarray, seq_target: np.ndarray) -> dict:
    """Compute L1, L2, Chamfer-L1, Chamfer-L2 across all frames.

    Each metric is averaged over frames so the result is a single scalar per metric.
    """
    return {
        'num_frames': int(seq_fitted.shape[0]),
        'l1':         float(l1(seq_fitted, seq_target).mean()),
        'l2':         float(l2(seq_fitted, seq_target).mean()),
        'chamfer_l1': float(chamfer_l1(seq_fitted, seq_target).mean()),
        'chamfer_l2': float(chamfer_l2(seq_fitted, seq_target).mean()),
    }


_METRIC_KEYS = ('l1', 'l2', 'chamfer_l1', 'chamfer_l2')


def _summary(metrics_all: list[dict]) -> dict:
    """Mean of each metric across all sequences (equivalent to
    ref/dt4d_evaluator/batch.py:run_batch's summary CSV row)."""
    if not metrics_all:
        return {k: float('nan') for k in _METRIC_KEYS}
    return {k: float(np.mean([m[k] for m in metrics_all])) for k in _METRIC_KEYS}


def save_metrics(metrics_all: list[dict], save_path: str) -> None:
    """Write per-sequence metrics + a summary block as JSON."""
    out = {
        'per_sequence': metrics_all,
        'summary':      _summary(metrics_all),
    }
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(out, indent=2))


def print_metrics(metrics_all: list[dict]) -> None:
    """Print per-sequence rows and a summary line to stdout."""
    header = f"{'animal':<14} {'sequence':<32} {'frames':>6}   " \
             f"{'l1':>10}  {'l2':>10}  {'chamfer_l1':>12}  {'chamfer_l2':>12}"
    print(header)
    print('-' * len(header))
    for m in metrics_all:
        print(
            f"{m.get('animal', ''):<14} "
            f"{m.get('sequence', ''):<32} "
            f"{m.get('num_frames', 0):>6}   "
            f"{m['l1']:>10.6f}  "
            f"{m['l2']:>10.6f}  "
            f"{m['chamfer_l1']:>12.6f}  "
            f"{m['chamfer_l2']:>12.6f}"
        )
    s = _summary(metrics_all)
    print('-' * len(header))
    print(
        f"{'mean':<14} {'':<32} {'':>6}   "
        f"{s['l1']:>10.6f}  "
        f"{s['l2']:>10.6f}  "
        f"{s['chamfer_l1']:>12.6f}  "
        f"{s['chamfer_l2']:>12.6f}"
    )


# -- loss curve plotting / printing --------------------------------------------

# Iteration checkpoints at which to print the mean-across-frames loss.
# Powers of 2 + nice round numbers, capped to n_iters at call-time.
_LOSS_CHECKPOINTS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2000)


def _print_loss_checkpoints(tag: str, losses_all: np.ndarray) -> None:
    """Print loss at predefined iteration checkpoints (mean over frames).

    `losses_all`: (T, n_iters) float32, NaN for skipped frames.
    """
    n_iters = losses_all.shape[1]
    # mean across frames, ignoring NaN (skipped frames like rest-pose frame 0)
    with np.errstate(invalid='ignore'):
        mean_per_iter = np.nanmean(losses_all, axis=0)   # (n_iters,)
    print(f'[{tag}] loss by iteration (mean across fitted frames):')
    for k in _LOSS_CHECKPOINTS:
        if k > n_iters:
            break
        idx = k - 1
        print(f'  iter {k:>5}: {float(mean_per_iter[idx]):.6e}')
    # always show the final iteration too
    if n_iters not in _LOSS_CHECKPOINTS:
        print(f'  iter {n_iters:>5}: {float(mean_per_iter[-1]):.6e}   (final)')


def _plot_loss_curve(tag: str, losses_all: np.ndarray, save_path: Path) -> None:
    """Save a per-sequence loss-curve PNG.

    Thin translucent lines per frame + bold mean line, log-y.
    `losses_all`: (T, n_iters); NaN rows are dropped.
    """
    fit_mask = ~np.isnan(losses_all).all(axis=1)
    fitted   = losses_all[fit_mask]
    if fitted.size == 0:
        return
    n_iters = fitted.shape[1]
    xs = np.arange(1, n_iters + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    for row in fitted:
        ax.plot(xs, row, color='tab:blue', alpha=0.08, linewidth=0.8)
    ax.plot(xs, fitted.mean(axis=0), color='tab:red', linewidth=2.0, label='mean')
    ax.set_yscale('log')
    ax.set_xlabel('iteration')
    ax.set_ylabel('per-vertex MSE loss')
    ax.set_title(f'{tag}  (T={fitted.shape[0]} fitted frames)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(loc='upper right')
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# -- orchestrator --------------------------------------------------------------


class Benchmark:
    """End-to-end rigging benchmark: optimize each sequence, compute metrics, save.

    Switches:
      plot_loss : if True, tracks per-iteration loss, saves PNG per sequence,
                  and prints checkpoint losses so you can decide on iter budget.
      viz_glb   : if True, saves an animated GLB of the fitted mesh per sequence.
    """

    def __init__(
        self,
        hdf5_path:           str,
        rigging_result_path: str,
        save_path:           str,
        *,
        mode:          str   = 'skeleton',   # 'skeleton' | 'gb'
        gb_hdf5_path:  str | None = None,    # required when mode='gb'
        n_iters:       int   = 500,
        lr:            float = 1e-2,
        device:        str   = 'cuda',
        plot_loss:     bool  = False,
        loss_plot_dir: str   = 'results/loss_curves',
        viz_glb:       bool  = False,
        viz_dir:       str   = 'results/viz',
        viz_fps:       float = 30.0,
        save_history:  bool  = False,
        history_dir:   str   = 'results/history',
    ):
        if mode not in ('skeleton', 'gb'):
            raise ValueError(f"mode must be 'skeleton' or 'gb', got {mode!r}")
        self.mode          = mode
        self.data          = Dataset(
            hdf5_path, rigging_result_path,
            gb_hdf5_path=gb_hdf5_path, mode=mode,
        )
        self.save_path     = save_path
        self.n_iters       = n_iters
        self.lr            = lr
        self.device        = device
        self.plot_loss     = plot_loss
        self.loss_plot_dir = Path(loss_plot_dir)
        self.viz_glb       = viz_glb
        self.viz_dir       = Path(viz_dir)
        self.viz_fps       = viz_fps
        self.save_history  = save_history
        self.history_dir   = Path(history_dir)

    def run_benchmark(self) -> list[dict]:
        metrics_all: list[dict] = []
        for sample in self.data:
            item         = sample['item']
            mesh_init    = sample['mesh_init']
            rigging_init = sample['rigging_init']
            seq_target   = sample['seq_target']
            faces        = sample['faces']
            tag          = f'{item.animal}/{item.sequence}'

            if self.mode == 'skeleton':
                print(f'[{tag}] [skeleton] fitting {seq_target.shape[0]} frames '
                      f'(V={seq_target.shape[1]}, J={rigging_init.joints.shape[0]})')
                seq_fitted, losses_all, joints_seq = optimizer(
                    mesh_init, rigging_init, seq_target,
                    n_iters=self.n_iters, lr=self.lr, device=self.device,
                )
                viz_extras = dict(joints_seq=joints_seq)
                history_extras = dict(joints=joints_seq)

            elif self.mode == 'gb':
                gb_0 = sample['gb_init']
                print(f'[{tag}] [gb] fitting {seq_target.shape[0]} frames '
                      f'(V={seq_target.shape[1]}, S={gb_0.center.shape[0]})')
                seq_fitted, losses_all, gb_seq = fit_gb_sequence(
                    gb_0, mesh_init, faces, seq_target,
                    n_iters=self.n_iters, lr=self.lr, device=self.device,
                )
                viz_extras = dict(gb_seq=gb_seq)
                history_extras = dict(
                    gb_center      = gb_seq['center'],
                    gb_orientation = gb_seq['orientation'],
                    gb_scaling     = gb_seq['scaling'],
                )

            else:
                raise ValueError(f'unknown mode: {self.mode!r}')

            if self.plot_loss:
                _print_loss_checkpoints(tag, losses_all)
                _plot_loss_curve(
                    tag, losses_all,
                    self.loss_plot_dir / f'{item.animal}__{item.sequence}.png',
                )

            if self.viz_glb:
                stem = f'{item.animal}__{item.sequence}'
                fitted_glb         = self.viz_dir / f'{stem}__fitted.glb'
                fitted_overlay_glb = self.viz_dir / f'{stem}__fitted_overlay.glb'
                gt_glb             = self.viz_dir / f'{stem}__gt.glb'
                # bare fitted mesh (directly comparable to __gt.glb)
                write_glb(
                    mesh_init, rigging_init, seq_fitted, faces,
                    fitted_glb, fps=self.viz_fps,
                )
                # fitted mesh + skeleton / GB overlay
                write_glb(
                    mesh_init, rigging_init, seq_fitted, faces,
                    fitted_overlay_glb, fps=self.viz_fps,
                    **viz_extras,
                )
                # ground-truth mesh (no overlay)
                write_glb(
                    mesh_init, rigging_init, seq_target, faces,
                    gt_glb, fps=self.viz_fps,
                )
                print(f'[{tag}] wrote {fitted_glb} + {fitted_overlay_glb} + {gt_glb}')

            if self.save_history:
                hist_path = (
                    self.history_dir / f'{item.animal}__{item.sequence}.npz'
                )
                hist_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    hist_path,
                    losses  = losses_all,                    # (T, n_iters) float32
                    n_iters = np.int32(self.n_iters),
                    lr      = np.float32(self.lr),
                    mode    = np.bytes_(self.mode),
                    **history_extras,
                )
                print(f'[{tag}] wrote {hist_path}')

            metrics = compute_metrics(seq_fitted, seq_target)
            metrics['animal']   = item.animal
            metrics['sequence'] = item.sequence
            metrics_all.append(metrics)

        save_metrics(metrics_all, self.save_path)
        print_metrics(metrics_all)
        return metrics_all
