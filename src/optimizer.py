"""Differentiable FK + LBS rigging fit.

Per-frame Adam optimization of (axis_angle, root_trans) against a target mesh
via Rodrigues -> forward kinematics -> linear blend skinning. Ported verbatim
from the reference so the mathematical behavior is identical.
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from .dataset import Rigging


# *ported from ref/dt4d_optimizer/optimizer/transforms.py:axis_angle_to_matrix
def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula: (J, 3) axis-angle -> (J, 3, 3) rotation matrices.
    Direction = rotation axis; magnitude = angle theta.
    """
    angle = torch.norm(axis_angle, dim=-1, keepdim=True).clamp(min=1e-8)
    axis  = axis_angle / angle

    cos_a = torch.cos(angle).unsqueeze(-1)   # (J, 1, 1)
    sin_a = torch.sin(angle).unsqueeze(-1)

    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros   = torch.zeros_like(x)

    K = torch.stack([
        zeros, -z,  y,
        z,  zeros, -x,
        -y,  x,  zeros,
    ], dim=-1).reshape(-1, 3, 3)

    I = torch.eye(3, device=axis_angle.device).unsqueeze(0)
    return cos_a * I + sin_a * K + (1 - cos_a) * torch.bmm(
        axis.unsqueeze(-1), axis.unsqueeze(-2)
    )


# *ported from ref/dt4d_optimizer/optimizer/transforms.py:forward_kinematics
def forward_kinematics(
    joints:     torch.Tensor,  # (J, 3)  rest-pose joint positions
    parents:    list,          # length J; None for root, int index otherwise
    R:          torch.Tensor,  # (J, 3, 3) local rotation per joint
    root_trans: torch.Tensor,  # (3,) global root translation
) -> torch.Tensor:             # (J, 4, 4) per-joint skinning matrices
    """Propagate local rotations root->leaves.
        global_R[j]   = global_R[parent] @ R[j]
        global_pos[j] = global_pos[parent] + global_R[parent] @ (joints[j] - joints[parent])
    Skinning matrix T[j]:
        T[j, :3, :3] = global_R[j]
        T[j, :3,  3] = global_pos[j] - global_R[j] @ joints[j]
    """
    J      = joints.shape[0]
    device = joints.device

    global_R   = [None] * J
    global_pos = [None] * J

    for j in range(J):
        p = parents[j]
        if p is None:
            global_R[j]   = R[j]
            global_pos[j] = joints[j] + root_trans
        else:
            global_R[j]   = global_R[p] @ R[j]
            global_pos[j] = global_pos[p] + global_R[p] @ (joints[j] - joints[p])

    T = torch.zeros(J, 4, 4, device=device)
    for j in range(J):
        T[j, :3, :3] = global_R[j]
        T[j, :3,  3] = global_pos[j] - global_R[j] @ joints[j]
        T[j,  3,  3] = 1.0
    return T


# *ported from ref/dt4d_optimizer/optimizer/transforms.py:lbs
def lbs(
    v0: torch.Tensor,  # (V, 3)    rest-pose vertices
    W:  torch.Tensor,  # (V, J)    skinning weights (each row sums to 1)
    T:  torch.Tensor,  # (J, 4, 4) per-joint skinning matrices from FK
) -> torch.Tensor:     # (V, 3)    posed vertices
    """Linear Blend Skinning: v_pred[i] = sum_j  W[i,j] * T[j] @ v0_hom[i]"""
    V = v0.shape[0]
    v0_hom     = torch.cat([v0, torch.ones(V, 1, device=v0.device)], dim=-1)
    Tv         = torch.einsum('jab,vb->jva', T, v0_hom)
    v_pred_hom = torch.einsum('vj,jva->va', W, Tv)
    return v_pred_hom[:, :3]


# *ported from ref/dt4d_optimizer/optimizer/fit.py:_fit_frame
# Local modifications:
#   - also returns per-iteration losses (for loss-curve plotting)
#   - also returns per-frame posed joint positions (for skeleton overlay viz)
def _fit_frame(
    v0:         torch.Tensor,        # (V, 3) rest-pose vertices
    W:          torch.Tensor,        # (V, J) skinning weights
    joints:     torch.Tensor,        # (J, 3) rest-pose joint positions
    parents:    list,
    target:     torch.Tensor,        # (V, 3) target vertices for this frame
    n_iters:    int,
    lr:         float,
    axis_angle: torch.Tensor | None, # warm-start from previous frame
    root_trans: torch.Tensor | None,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Fit one frame via Adam.

    Returns (best_verts, axis_angle, root_trans, losses, best_joints).
      best_verts  : (V, 3)  float32 — prediction at the lowest-loss iteration
      best_joints : (J, 3)  float32 — posed joint positions at the same iter
      losses      : (n_iters,) float32 — loss at each Adam step
    """
    J      = joints.shape[0]
    device = v0.device

    if axis_angle is not None:
        aa = axis_angle.detach().clone().requires_grad_(True)
        rt = root_trans.detach().clone().requires_grad_(True)
    else:
        aa = torch.zeros(J, 3, device=device, requires_grad=True)
        rt = torch.zeros(3,   device=device, requires_grad=True)

    opt         = torch.optim.Adam([aa, rt], lr=lr)
    best_loss   = float('inf')
    best_verts  = None
    best_joints = None
    losses      = np.zeros(n_iters, dtype=np.float32)

    for i in range(n_iters):
        opt.zero_grad()
        R_mats = axis_angle_to_matrix(aa)
        T_mats = forward_kinematics(joints, parents, R_mats, rt)
        v_pred = lbs(v0, W, T_mats)
        loss   = ((v_pred - target) ** 2).mean()
        loss.backward()
        opt.step()

        losses[i] = loss.item()
        if loss.item() < best_loss:
            best_loss  = loss.item()
            best_verts = v_pred.detach().cpu().numpy()
            # posed joint positions: T_mats[:, :3, :3] @ joints + T_mats[:, :3, 3]
            # this inverts the `T[:3, 3] = global_pos - global_R @ joints` step
            # inside forward_kinematics, giving back the world-space joint locations
            posed = (T_mats[:, :3, :3] @ joints.unsqueeze(-1)).squeeze(-1) \
                    + T_mats[:, :3, 3]
            best_joints = posed.detach().cpu().numpy()

    return best_verts, aa, rt, losses, best_joints


# *ported from ref/dt4d_optimizer/optimizer/fit.py:fit_sequence
# Local modifications:
#   - additionally returns per-iteration loss curves (T, n_iters) for plotting
#   - additionally returns per-frame posed joint positions (T, J, 3) for viz
#   These extras are always returned (compute cost is negligible); callers may
#   discard them.
def fit_sequence(
    rig:       Rigging,
    verts_seq: np.ndarray,   # (T, V, 3) float32 — target mesh sequence
    v0:        np.ndarray,   # (V, 3)    float32 — rest-pose vertices the rig was built from
    n_iters:   int   = 500,
    lr:        float = 1e-2,
    device:    str   = 'cuda',
    verbose:   bool  = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the rig to every frame of verts_seq using FK + LBS + Adam.

    v0 is the rest-pose mesh the rig was built from (kept separate from rig.npz).
    All T frames are fitted.

    Returns (out_verts, losses_all, joints_seq):
      out_verts  : (T, V, 3)      float32 — fitted mesh sequence
      losses_all : (T, n_iters)   float32 — per-iter loss per frame; skipped
                                            frames (e.g. rest-pose frame 0) are
                                            filled with NaN
      joints_seq : (T, J, 3)      float32 — posed joint positions per frame;
                                            skipped frames use rest-pose joints
    """
    T, V, _ = verts_seq.shape
    J       = rig.joints.shape[0]

    joints  = torch.tensor(rig.joints,  device=device)
    W       = torch.tensor(rig.weights, device=device)
    v0_t    = torch.tensor(v0,          device=device)

    out        = np.zeros((T, V, 3),      dtype=np.float32)
    losses_all = np.full((T, n_iters), np.nan, dtype=np.float32)
    joints_seq = np.tile(
        rig.joints.astype(np.float32)[None, ...], (T, 1, 1)
    )   # default: rest-pose joints; overwritten below for fitted frames
    prev_aa    = None
    prev_rt    = None

    # if frame 0 is identical to the rest pose, skip fitting and copy directly
    frame0_is_rest = (verts_seq[0] is v0) or np.array_equal(verts_seq[0], v0)
    start = 0
    if frame0_is_rest:
        out[0] = v0
        # joints_seq[0] already set to rest-pose joints above
        start  = 1
        if verbose:
            print('frame 0 == rest pose, skipping fit')

    frames = range(start, T)
    if verbose:
        frames = tqdm(frames, desc='fitting frames')

    for t in frames:
        target = torch.tensor(verts_seq[t], device=device)
        best_verts, prev_aa, prev_rt, frame_losses, best_joints = _fit_frame(
            v0_t, W, joints, rig.parents, target,
            n_iters, lr, prev_aa, prev_rt,
        )
        out[t] = best_verts
        losses_all[t] = frame_losses
        joints_seq[t] = best_joints

    return out, losses_all, joints_seq
