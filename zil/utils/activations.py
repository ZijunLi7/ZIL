# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# See license/THIRD_PARTY_NOTICES.md for the applicable third-party license.


import math

import torch
import torch.nn.functional as F


def base_pose_act(pose_enc, act_type="linear", safe_inv_log_knee=3.5):
    """
    Apply basic activation function to pose parameters.

    Args:
        pose_enc: Tensor containing encoded pose parameters
        act_type: Activation type ("linear", "inv_log", "safe_inv_log",
            "exp", "relu")
        safe_inv_log_knee: Activated coordinate magnitude where the linear
            tail begins when ``act_type="safe_inv_log"``.

    Returns:
        Activated pose parameters
    """
    if act_type == "linear":
        return pose_enc
    elif act_type == "inv_log":
        return inverse_log_transform(pose_enc)
    elif act_type == "safe_inv_log":
        return safe_inverse_log_transform(pose_enc, knee=safe_inv_log_knee)
    elif act_type == "exp":
        return torch.exp(pose_enc)
    elif act_type == "relu":
        return F.relu(pose_enc)
    else:
        raise ValueError(f"Unknown act_type: {act_type}")


def activate_head(
    out,
    activation="norm_exp",
    conf_activation="expp1",
    safe_inv_log_knee=3.5,
):
    """
    Process network output to extract 3D points and confidence values.

    Args:
        out: Network output tensor (B, C, H, W)
        activation: Activation type for 3D points
        conf_activation: Activation type for confidence values
        safe_inv_log_knee: Activated coordinate magnitude where the linear
            tail begins when ``activation="safe_inv_log"``.

    Returns:
        Tuple of (3D points tensor, confidence tensor)
    """
    # Move channels from last dim to the 4th dimension => (B, H, W, C)
    fmap = out.permute(0, 2, 3, 1)  # B,H,W,C expected

    # Split into xyz (first C-1 channels) and confidence (last channel)
    xyz = fmap[:, :, :, :-1]
    conf = fmap[:, :, :, -1]

    if activation == "norm_exp":
        d = xyz.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        xyz_normed = xyz / d
        pts3d = xyz_normed * torch.expm1(d)
    elif activation == "norm":
        pts3d = xyz / xyz.norm(dim=-1, keepdim=True)
    elif activation == "exp":
        pts3d = torch.exp(xyz)
    elif activation == "relu":
        pts3d = F.relu(xyz)
    elif activation == "inv_log":
        pts3d = inverse_log_transform(xyz)
    elif activation == "safe_inv_log":
        pts3d = safe_inverse_log_transform(xyz, knee=safe_inv_log_knee)
    elif activation == "xy_inv_log":
        xy, z = xyz.split([2, 1], dim=-1)
        z = inverse_log_transform(z)
        pts3d = torch.cat([xy * z, z], dim=-1)
    elif activation == "sigmoid":
        pts3d = torch.sigmoid(xyz)
    elif activation == "linear":
        pts3d = xyz
    else:
        raise ValueError(f"Unknown activation: {activation}")

    if conf_activation == "expp1":
        conf_out = 1 + conf.exp()
    elif conf_activation == "expp0":
        conf_out = conf.exp()
    elif conf_activation == "sigmoid":
        conf_out = torch.sigmoid(conf)
    else:
        raise ValueError(f"Unknown conf_activation: {conf_activation}")

    return pts3d, conf_out


def inverse_log_transform(y):
    """
    Apply inverse log transform: sign(y) * (exp(|y|) - 1)

    Args:
        y: Input tensor

    Returns:
        Transformed tensor
    """
    return torch.sign(y) * (torch.expm1(torch.abs(y)))


def safe_inverse_log_transform(y, knee=3.5):
    """Inverse-log transform with a C1-continuous linear tail.

    The transform matches ``inverse_log_transform`` while the activated
    magnitude is at most ``knee``. Beyond that point it continues linearly,
    which keeps distant points representable while bounding the derivative by
    ``1 + knee``.

    Args:
        y: Raw point-head output.
        knee: Activated coordinate magnitude where exponential growth changes
            to linear growth. Must be finite and strictly positive.
    """
    knee = float(knee)
    if not math.isfinite(knee) or knee <= 0.0:
        raise ValueError(f"safe inv-log knee must be finite and > 0, got {knee}")

    threshold = math.log1p(knee)
    max_slope = 1.0 + knee

    # Evaluate both signed branches without ever exponentiating a large
    # positive value. torch.where then selects the branch matching y's sign.
    positive = torch.expm1(y.clamp(max=threshold))
    positive = positive + max_slope * F.relu(y - threshold)

    neg_y = -y
    negative_magnitude = torch.expm1(neg_y.clamp(max=threshold))
    negative_magnitude = negative_magnitude + max_slope * F.relu(neg_y - threshold)

    return torch.where(y >= 0, positive, -negative_magnitude)
