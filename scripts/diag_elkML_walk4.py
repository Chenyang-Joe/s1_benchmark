"""Standalone diagnostic for elkML_Walk4 under GB mode.

For every (frame t, fitted vertex v_fit), compute:
    d[t, v] = min_{v_gt in seq_target[t]} ||seq_fitted[t, v_fit] − v_gt||_2
(i.e. one-sided chamfer distance: fitted -> nearest gt).

Then analyse:
  1) heatmap of d[t, v]
  2) top-K vertices by across-frames variation (max − min) — plot their d(t) curves
  3) for the frames where those vertices spike, plot the per-iter global loss
     curve to check convergence.

Outputs land in results/diagnostic/elkML_Walk4/.

This is NOT part of the main pipeline — it loads elkML_Walk4 directly by
hdf5 key and bypasses Dataset.items discovery (since we don't have an elkML
rig.npz locally).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ensure project root is importable
_ROOT = Path(__file__).resolve().parent.parent
os.chdir(_ROOT)
sys.path.insert(0, str(_ROOT))

import h5py
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                   # noqa: E402
import numpy as np                                # noqa: E402
import torch                                      # noqa: E402

from src.dataset import GBRigging, Item, load_gb  # noqa: E402
from src.gb_optimizer import fit_gb_sequence      # noqa: E402


# ---------- config ----------

HDF5_MESH = '/home/ubuntu/data/CMapdata/AMData/mesh_animation_dataset/dt4d.hdf5'
HDF5_GB   = '/home/ubuntu/data/CMapdata/AMData/gen_result/dt4d_120_gen_exp/gb_caption.hdf5'
ANIMAL    = 'elkML'
SEQUENCE  = 'elkML_Walk4'
HDF5_KEY  = f'{ANIMAL}/{SEQUENCE}'

N_ITERS   = 500
LR        = 1e-2
DEVICE    = 'cuda'
TOP_K     = 10                               # how many worst vertices to inspect
OUT_DIR   = Path('results/diagnostic') / SEQUENCE
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------- load data ----------

print(f'[diag] loading {HDF5_KEY} ...')
with h5py.File(HDF5_MESH, 'r') as f:
    gt_seq = f[HDF5_KEY]['vertices'][:].astype(np.float32)   # (T, V, 3)
    faces  = f[HDF5_KEY]['faces'][:].astype(np.int32)        # (F, 3)
mesh_init = gt_seq[0].copy()                                 # (V, 3)
T, V, _ = gt_seq.shape
print(f'       T={T} V={V} F={faces.shape[0]}')

# reuse load_gb (handles full [0,1]->[-1,1] + un-normalize + y→z-up un-swap)
dummy_item = Item(animal=ANIMAL, sequence=SEQUENCE,
                  rig_path=Path('/'), hdf5_key=HDF5_KEY)
gb_0: GBRigging = load_gb(HDF5_GB, dummy_item)
S = gb_0.center.shape[0]
print(f'       GB S={S}  scaling mean={gb_0.scaling.mean():.4f}')


# ---------- run GB fit ----------

print(f'[diag] fitting {N_ITERS} iters × {T} frames on {DEVICE} ...')
seq_fitted, losses_all, gb_seq = fit_gb_sequence(
    gb_0, mesh_init, faces, gt_seq,
    n_iters=N_ITERS, lr=LR, device=DEVICE, verbose=True,
)
print(f'       seq_fitted {seq_fitted.shape}  losses {losses_all.shape}')


# ---------- per-frame per-vertex nearest-gt distance (GPU, chunked) ----------

print(f'[diag] computing per-vertex nearest-gt distance ...')

def per_vertex_nn_dist(fitted: np.ndarray, target: np.ndarray,
                       chunk: int = 512) -> np.ndarray:
    """For each (t, v), return min_{vg in target[t]} ||fitted[t, v] − vg||₂.
    Shape: (T, V) float32.
    """
    T_, V_, _ = fitted.shape
    out = np.empty((T_, V_), dtype=np.float32)
    for t in range(T_):
        p = torch.tensor(fitted[t], device=DEVICE, dtype=torch.float32)   # (V, 3)
        q = torch.tensor(target[t], device=DEVICE, dtype=torch.float32)   # (V, 3)
        mins = []
        for i in range(0, V_, chunk):
            diff = p[i:i+chunk, None, :] - q[None, :, :]                   # (C, V, 3)
            d2   = (diff ** 2).sum(-1)                                     # (C, V)
            mins.append(d2.min(dim=1).values.sqrt())                       # (C,)
        out[t] = torch.cat(mins).cpu().numpy()
    return out

dist = per_vertex_nn_dist(seq_fitted, gt_seq)         # (T, V)
print(f'       dist shape={dist.shape}  mean={dist.mean():.4e}  max={dist.max():.4e}')


# ---------- identify worst-varying vertices ----------

# variation metric: max − min across frames per vertex
v_range = dist.max(axis=0) - dist.min(axis=0)        # (V,)
# also consider pure max (extreme frames)
v_max   = dist.max(axis=0)
# top-K by variation:
top_var_idx = np.argsort(v_range)[::-1][:TOP_K]       # worst first
top_max_idx = np.argsort(v_max)[::-1][:TOP_K]
# union (for plotting)
union_idx = np.unique(np.concatenate([top_var_idx, top_max_idx]))
print(f'       top-{TOP_K} by variation: v_range[{top_var_idx}] = {v_range[top_var_idx].round(5)}')
print(f'       top-{TOP_K} by max      : v_max[{top_max_idx}]   = {v_max[top_max_idx].round(5)}')

# For each top-variation vertex, identify the "spike frame(s)"
spike_frames = []
for v in top_var_idx:
    t_spike = int(dist[:, v].argmax())
    spike_frames.append((v, t_spike, float(dist[t_spike, v])))
spike_frames.sort(key=lambda x: -x[2])


# ---------- save raw numbers ----------

npz_path = OUT_DIR / 'per_vertex_nn_dist.npz'
np.savez_compressed(
    npz_path,
    dist       = dist,                    # (T, V)
    losses     = losses_all,              # (T, n_iters)
    gb_center  = gb_seq['center'],        # (T, S, 3)
    gb_orient  = gb_seq['orientation'],   # (T, S, 4)
    top_var_v  = top_var_idx,
    top_max_v  = top_max_idx,
    n_iters    = np.int32(N_ITERS),
    lr         = np.float32(LR),
)
print(f'[diag] wrote {npz_path}')


# ---------- plots ----------

# 1) heatmap (T, V) — log scale brings out the spikes
print(f'[diag] plot 1: heatmap')
fig, ax = plt.subplots(figsize=(14, 5))
im = ax.imshow(
    np.log10(dist + 1e-8), aspect='auto',
    cmap='magma', interpolation='nearest',
    origin='lower',
)
ax.set_xlabel('vertex index')
ax.set_ylabel('frame')
ax.set_title(f'{SEQUENCE}: log10(per-vertex min-distance-to-gt)')
cb = fig.colorbar(im, ax=ax)
cb.set_label('log10(d)')
fig.tight_layout()
fig.savefig(OUT_DIR / 'heatmap_distance_T_V.png', dpi=120)
plt.close(fig)

# 2) top-K worst-varying vertex trajectories
print(f'[diag] plot 2: top-K vertex trajectories')
fig, ax = plt.subplots(figsize=(10, 5))
ts = np.arange(T)
for v in top_var_idx:
    ax.plot(ts, dist[:, v], linewidth=1.2, alpha=0.85,
            label=f'v={v} (range={v_range[v]:.4f})')
ax.set_xlabel('frame')
ax.set_ylabel('min distance to nearest GT vertex')
ax.set_yscale('log')
ax.set_title(f'{SEQUENCE}: top-{TOP_K} worst-varying vertices (nearest-GT distance)')
ax.legend(fontsize=8, loc='upper right', ncol=2)
ax.grid(True, which='both', alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / 'top_vertices_trajectory.png', dpi=120)
plt.close(fig)

# 3) Loss curves for the spike frames of top-K vertices
print(f'[diag] plot 3: loss curves of spike frames')
spike_t = sorted(set(t for _, t, _ in spike_frames))
fig, ax = plt.subplots(figsize=(10, 5))
xs = np.arange(1, N_ITERS + 1)
colors = plt.cm.tab10(np.linspace(0, 1, len(spike_t)))
for t_spike, c in zip(spike_t, colors):
    loss_row = losses_all[t_spike]
    ax.plot(xs, loss_row, color=c, linewidth=1.3, alpha=0.9,
            label=f'frame {t_spike}  final_loss={loss_row[-1]:.2e}')
ax.set_xlabel('iteration')
ax.set_ylabel('frame-level MSE loss')
ax.set_yscale('log')
ax.set_title(f'{SEQUENCE}: Adam loss curves at spike frames of worst-varying vertices')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, which='both', alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / 'loss_curves_worst_frames.png', dpi=120)
plt.close(fig)


# ---------- text summary ----------

lines: list[str] = []
lines.append(f'== diagnostic: {SEQUENCE} (GB mode, n_iters={N_ITERS}) ==')
lines.append(f'T = {T}   V = {V}   S = {S}')
lines.append('')
lines.append(f'[overall distance stats]')
lines.append(f'  mean per-vertex NN dist : {dist.mean():.6e}')
lines.append(f'  max  per-vertex NN dist : {dist.max():.6e}  @ (t={int(dist.argmax()//V)}, v={int(dist.argmax()%V)})')
lines.append(f'  mean across frames of mean-per-vertex : {dist.mean(axis=1).mean():.6e}')
lines.append(f'  max  across frames of max-per-vertex  : {dist.max(axis=1).max():.6e}')
lines.append('')
lines.append(f'[top-{TOP_K} worst-varying vertices (by max − min across frames)]')
lines.append(f'  {"rank":>4}  {"v_idx":>8}  {"v_range":>12}  {"v_max":>12}  {"spike@t":>8}')
for r, (v, t, d) in enumerate(spike_frames):
    lines.append(f'  {r:>4}  {v:>8}  {v_range[v]:>12.6f}  {v_max[v]:>12.6f}  {t:>8}')
lines.append('')
lines.append(f'[convergence at spike frames — final loss vs best loss]')
lines.append(f'  {"t":>4}  {"loss[0]":>12}  {"loss[-1]":>12}  {"loss.min":>12}  {"drop_x":>8}')
for t_spike in sorted(set(t for _, t, _ in spike_frames)):
    l = losses_all[t_spike]
    drop = float(l[0]) / max(float(l[-1]), 1e-20)
    lines.append(f'  {t_spike:>4}  {l[0]:>12.4e}  {l[-1]:>12.4e}  {l.min():>12.4e}  {drop:>8.2f}')

summary_path = OUT_DIR / 'summary.txt'
summary_path.write_text('\n'.join(lines))
print(f'[diag] wrote {summary_path}')
print('\n'.join(lines))
