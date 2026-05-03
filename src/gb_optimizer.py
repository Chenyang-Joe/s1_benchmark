"""Differentiable Gaussian-Bones rigging fit.

Given a first-frame GB rig (center_0, scaling_0, orientation_0) and a target
mesh sequence, per-frame optimize (center_t, orientation_t) via Adam so the
GB-deformed rest mesh matches the target at frame t. `scaling` is frozen to
the rest-pose value (fixed during optimization per the task spec).

Math ported from CANOR_GAUSS/src/stage1/models/modules/gaussian_bone.py:
    - _compute_topology_weight_kring  (GPU k-ring BFS; binary S×V mask)
    - get_gaussian_bone_weight        (Mahalanobis → softmax → topology mask → renormalize)
    - deformation_std                 (weighted rigid blend: v' = Σ_s w * (R_rel @ (v - c0) + c1))
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .dataset import GBRigging


# --------------------------------------------------------------------------
# Quaternion utilities (inlined; CANOR_GAUSS uses pytorch3d, we don't depend
# on it here — the math below is equivalent).
# --------------------------------------------------------------------------


# *inlined from CANOR_GAUSS/src/stage1/models/utils.py:quaternion_to_matrix
# (whose body delegates to pytorch3d.transforms.quaternion_to_matrix; the
# formula here is the manual expansion from the commented-out reference in
# the same file)
def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) unit quaternion (w, x, y, z) -> (..., 3, 3) rotation matrix."""
    r, i, j, k = torch.unbind(q, -1)
    two_s = 2.0 / (q * q).sum(-1)
    o = torch.stack(
        [
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ],
        -1,
    )
    return o.reshape(q.shape[:-1] + (3, 3))


def axis_angle_to_quaternion(aa: torch.Tensor) -> torch.Tensor:
    """(..., 3) axis-angle -> (..., 4) unit quaternion (w, x, y, z).

    Uses exp-map convention: angle = ||aa||, axis = aa / angle (or identity
    quaternion at angle 0). Safe near zero.
    """
    angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    axis  = aa / angle
    half  = 0.5 * angle
    w = torch.cos(half)
    xyz = torch.sin(half) * axis
    return torch.cat([w, xyz], dim=-1)


def quaternion_mul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Hamilton product (..., 4) ⊗ (..., 4)  in (w, x, y, z) order."""
    pw, px, py, pz = p.unbind(-1)
    qw, qx, qy, qz = q.unbind(-1)
    return torch.stack(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        dim=-1,
    )


# --------------------------------------------------------------------------
# Topology weight (GPU k-ring BFS).
# --------------------------------------------------------------------------


# *ported from CANOR_GAUSS/src/stage1/models/modules/gaussian_bone.py:_connected_components_gpu
def _connected_components_gpu(edges: torch.Tensor, V: int,
                              device: torch.device) -> torch.Tensor:
    labels = torch.arange(V, device=device, dtype=torch.long)
    if edges.shape[0] == 0:
        return labels
    src = edges[:, 0]
    dst = edges[:, 1]
    for _ in range(20):
        labels_src = labels[src]
        labels_dst = labels[dst]
        labels.scatter_reduce_(0, src, labels_dst, reduce='amin', include_self=True)
        labels.scatter_reduce_(0, dst, labels_src, reduce='amin', include_self=True)
        labels = labels[labels]
    return labels


# *ported from CANOR_GAUSS/src/stage1/models/modules/gaussian_bone.py:_compute_topology_weight_kring
@torch.no_grad()
def _compute_topology_weight_kring(verts: torch.Tensor, faces: torch.Tensor,
                                    centers: torch.Tensor) -> torch.Tensor:
    """GPU k-ring topology mask. Returns (S, V) binary float tensor."""
    device = verts.device
    V = verts.shape[0]
    S = centers.shape[0]
    faces = faces.to(device).long()

    # Build edges + avg edge length
    edges_raw = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]], dim=0)
    edges = torch.unique(torch.sort(edges_raw, dim=1).values, dim=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    edge_lengths = (verts[edges[:, 0]] - verts[edges[:, 1]]).norm(dim=1)
    valid = torch.isfinite(edge_lengths) & (edge_lengths > 0)
    avg_edge = edge_lengths[valid].mean() if valid.any() else torch.tensor(1e-2, device=device)
    avg_edge = avg_edge.clamp(min=1e-6)
    average_radius = 0.2
    k_hops = max(1, int((average_radius / avg_edge).item()))

    # Sparse adjacency with self-loops
    self_idx = torch.arange(V, device=device)
    src = torch.cat([edges[:, 0], edges[:, 1], self_idx])
    dst = torch.cat([edges[:, 1], edges[:, 0], self_idx])
    adj = torch.sparse_coo_tensor(
        torch.stack([src, dst]),
        torch.ones(src.shape[0], device=device),
        (V, V),
    ).coalesce()
    adj = torch.sparse_coo_tensor(
        adj.indices(), torch.ones_like(adj.values()), (V, V)
    ).coalesce().float()

    # Connected components
    comp_labels = _connected_components_gpu(edges, V, device)
    _, comp_labels = torch.unique(comp_labels, return_inverse=True)
    n_comp = comp_labels.max().item() + 1

    dists = torch.cdist(centers.float(), verts.float())                   # (S, V)
    labels_exp = comp_labels[None, :].expand(S, -1)                        # (S, V)
    min_dist = torch.full((S, n_comp), float('inf'), device=device)
    min_dist.scatter_reduce_(1, labels_exp, dists, reduce='amin')

    dist_factor = 0.7
    dist_compul = (min_dist / avg_edge * dist_factor).long().clamp(max=k_hops)

    comp_min_for_v = min_dist.gather(1, labels_exp)
    is_seed = dists <= (comp_min_for_v + 1e-6)
    delay_per_v = dist_compul.gather(1, labels_exp)

    mask = torch.zeros(V, S, device=device, dtype=torch.float32)
    for i in range(k_hops):
        new_seeds = (is_seed & (delay_per_v == i)).T.float()
        mask = ((mask + new_seeds) > 0).float()
        mask = (torch.sparse.mm(adj, mask) > 0).float()

    tw = mask.T    # (S, V)

    # Ensure every vertex is covered by at least k_target queries
    attach_counts = tw.sum(0)
    non_zero = attach_counts[attach_counts > 0]
    avg_attach = int(non_zero.mean().item()) if non_zero.numel() > 0 else 1
    base_limit = min(int(2 * (24 / S) ** 0.5), 1)
    k_target = max(min(avg_attach, base_limit), 1)

    _, top_k = dists.topk(k_target, dim=0, largest=False)
    for i in range(k_target):
        deficit = (attach_counts < (i + 1)).float()
        tw.scatter_add_(0, top_k[i:i + 1], deficit.unsqueeze(0))
    tw = (tw > 0).float()
    return tw


# --------------------------------------------------------------------------
# GB weighting + deformation.
# --------------------------------------------------------------------------


# *ported from CANOR_GAUSS/src/stage1/models/modules/gaussian_bone.py:get_gaussian_bone_weight
def get_gaussian_bone_weight(
    vert: torch.Tensor,                 # (N, 3)
    center: torch.Tensor,               # (S, 3)
    scaling: torch.Tensor,              # (S, 3)
    orientation: torch.Tensor,          # (S, 4) unit quat (w, x, y, z)
    topology_weight: torch.Tensor,      # (S, N) binary
) -> torch.Tensor:
    """Returns (N, S) weight matrix (rows sum to 1)."""
    diff = vert.unsqueeze(1) - center.unsqueeze(0)                      # (N, S, 3)
    R = quaternion_to_matrix(orientation)                               # (S, 3, 3)
    local_diff = torch.einsum('nsc,scd->nsd', diff, R)                  # (N, S, 3)
    s = scaling.unsqueeze(0).clamp(min=1e-4)                            # (1, S, 3)
    dist_sq = ((local_diff / s) ** 2).sum(-1)                           # (N, S)
    w = F.softmax(-0.5 * dist_sq, dim=-1)                               # (N, S)
    w = w * topology_weight.permute(1, 0)                               # (N, S)
    w = w / (w.sum(-1, keepdim=True) + 1e-8)
    return w


# *ported from CANOR_GAUSS/src/stage1/models/modules/gaussian_bone.py:deformation_std
def deformation_std(
    v0: torch.Tensor,       # (N, 3)    rest-pose vertices
    c0: torch.Tensor,       # (S, 3)    rest-pose GB centers
    q0: torch.Tensor,       # (S, 4)    rest-pose GB orientations (unit quat)
    c1: torch.Tensor,       # (S, 3)    posed GB centers
    q1: torch.Tensor,       # (S, 4)    posed GB orientations
    w:  torch.Tensor,       # (N, S)    rigging weights (rows sum to 1)
) -> torch.Tensor:
    """v'[n] = Σ_s w[n,s] · (R_rel[s] @ (v0[n] − c0[s]) + c1[s])
    where R_rel[s] = R(q1[s]) @ R(q0[s])^T.
    Returns (N, 3).
    """
    R0 = quaternion_to_matrix(q0)                                        # (S, 3, 3)
    R1 = quaternion_to_matrix(q1)                                        # (S, 3, 3)
    R_rel = torch.einsum('sij,skj->sik', R1, R0)                         # (S, 3, 3)
    diff = v0.unsqueeze(1) - c0.unsqueeze(0)                             # (N, S, 3)
    rotated = torch.einsum('sij,nsj->nsi', R_rel, diff)                  # (N, S, 3)
    v_per_bone = rotated + c1.unsqueeze(0)                               # (N, S, 3)
    return (w.unsqueeze(-1) * v_per_bone).sum(dim=1)                     # (N, 3)


# --------------------------------------------------------------------------
# Per-frame fitting.
# --------------------------------------------------------------------------


def _fit_frame(
    v0:          torch.Tensor,           # (V, 3)
    c0:          torch.Tensor,           # (S, 3)  fixed rest-pose GB centers
    q0:          torch.Tensor,           # (S, 4)  fixed rest-pose GB quats
    w:           torch.Tensor,           # (V, S)  fixed rigging weights
    target:      torch.Tensor,           # (V, 3)
    n_iters:     int,
    lr:          float,
    center_init: torch.Tensor | None,    # (S, 3)  warm-start for c_t
    aa_init:     torch.Tensor | None,    # (S, 3)  warm-start axis-angle delta
) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, np.ndarray]:
    """Adam on (center_t, axis_angle_delta_t). Returns
    (best_verts, best_center_np, best_orient_np, final_center, final_aa, losses).
    The orientation is parameterized as q_t = axis_angle_to_quat(aa_t) ⊗ q_0
    so aa_t = 0 corresponds to the rest-pose orientation.
    """
    S = c0.shape[0]
    device = v0.device

    if center_init is not None:
        c = center_init.detach().clone().requires_grad_(True)
    else:
        c = c0.detach().clone().requires_grad_(True)
    if aa_init is not None:
        aa = aa_init.detach().clone().requires_grad_(True)
    else:
        aa = torch.zeros(S, 3, device=device, requires_grad=True)

    opt         = torch.optim.Adam([c, aa], lr=lr)
    best_loss   = float('inf')
    best_verts  = None
    best_center = None
    best_orient = None
    losses      = np.zeros(n_iters, dtype=np.float32)

    for i in range(n_iters):
        opt.zero_grad()
        q_delta = axis_angle_to_quaternion(aa)                    # (S, 4)
        q_t     = quaternion_mul(q_delta, q0)                     # (S, 4)
        q_t     = q_t / q_t.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        v_pred = deformation_std(v0, c0, q0, c, q_t, w)           # (V, 3)
        loss   = ((v_pred - target) ** 2).mean()
        loss.backward()
        opt.step()

        losses[i] = loss.item()
        if loss.item() < best_loss:
            best_loss   = loss.item()
            best_verts  = v_pred.detach().cpu().numpy()
            best_center = c.detach().cpu().numpy()
            best_orient = q_t.detach().cpu().numpy()

    return best_verts, best_center, best_orient, c, aa, losses


def fit_gb_sequence(
    gb_0:      GBRigging,
    v0:        np.ndarray,     # (V, 3)
    faces:     np.ndarray,     # (F, 3)
    verts_seq: np.ndarray,     # (T, V, 3)
    n_iters:   int   = 500,
    lr:        float = 1e-2,
    device:    str   = 'cuda',
    verbose:   bool  = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit per-frame (center, orientation) of a frozen-scaling GB rig so that
    the GB-deformed rest mesh matches the target sequence.

    Returns (out_verts, losses_all, gb_seq):
      out_verts  : (T, V, 3)      float32 — fitted mesh sequence
      losses_all : (T, n_iters)   float32 — per-iter loss per frame; skipped
                                            frames (rest-pose frame 0) filled NaN
      gb_seq     : dict with
                     'center'      (T, S, 3) float32
                     'scaling'     (T, S, 3) float32  (constant = gb_0.scaling)
                     'orientation' (T, S, 4) float32  (unit quat w,x,y,z)
    """
    T, V, _ = verts_seq.shape
    S = gb_0.center.shape[0]

    # Move everything to device
    v0_t     = torch.tensor(v0,              device=device, dtype=torch.float32)
    faces_t  = torch.tensor(faces,           device=device, dtype=torch.long)
    c0_t     = torch.tensor(gb_0.center,     device=device, dtype=torch.float32)
    s0_t     = torch.tensor(gb_0.scaling,    device=device, dtype=torch.float32)
    q0_t     = torch.tensor(gb_0.orientation, device=device, dtype=torch.float32)

    # Precompute topology mask + rigging weights (both fixed by rest pose)
    with torch.no_grad():
        tw = _compute_topology_weight_kring(v0_t, faces_t, c0_t)           # (S, V)
        w  = get_gaussian_bone_weight(v0_t, c0_t, s0_t, q0_t, tw)           # (V, S)

    out        = np.zeros((T, V, 3),        dtype=np.float32)
    losses_all = np.full((T, n_iters), np.nan, dtype=np.float32)
    center_seq = np.tile(gb_0.center[None, ...].astype(np.float32), (T, 1, 1))
    orient_seq = np.tile(gb_0.orientation[None, ...].astype(np.float32), (T, 1, 1))
    scaling_seq= np.tile(gb_0.scaling[None, ...].astype(np.float32),  (T, 1, 1))
    prev_c = None
    prev_aa = None

    frame0_is_rest = (verts_seq[0] is v0) or np.array_equal(verts_seq[0], v0)
    start = 0
    if frame0_is_rest:
        out[0] = v0
        start  = 1
        if verbose:
            print('frame 0 == rest pose, skipping fit')

    frames = range(start, T)
    if verbose:
        frames = tqdm(frames, desc='fitting GB frames')

    for t in frames:
        target = torch.tensor(verts_seq[t], device=device, dtype=torch.float32)
        best_verts, best_c_np, best_q_np, prev_c, prev_aa, frame_losses = _fit_frame(
            v0_t, c0_t, q0_t, w, target,
            n_iters, lr, prev_c, prev_aa,
        )
        out[t] = best_verts
        losses_all[t] = frame_losses
        center_seq[t] = best_c_np
        orient_seq[t] = best_q_np

    gb_seq = {
        'center':      center_seq,
        'scaling':     scaling_seq,
        'orientation': orient_seq,
    }
    return out, losses_all, gb_seq
