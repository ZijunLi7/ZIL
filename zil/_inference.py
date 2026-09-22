"""Internal helpers shared by the public API and benchmark runner."""

from __future__ import annotations

import os
from pathlib import Path
import random

import numpy as np
import torch


def seed_inference(seed: int, deterministic: bool = False) -> None:
    if deterministic:
        # Must be set before the first cuBLAS operation in this process.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_pair(image, points, intrinsics, config=None):
    """Convert one public image/cloud pair to the released model input."""
    from .config import DEFAULT_CONFIG
    from .preprocess import adapt_batch

    points = np.asarray(points)
    K = np.asarray(intrinsics, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        raise ValueError(
            "points must be an Nx3 cloud with at least four points, in FLU meters"
        )
    if not np.isfinite(points).all() or not np.isfinite(K).all():
        raise ValueError("Non-finite points/intrinsics")
    if (
        K.shape != (3, 3)
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or not np.allclose(K[2], [0, 0, 1])
    ):
        raise ValueError("Expected calibrated pinhole intrinsics K, shape 3x3")

    cfg = {**(config or DEFAULT_CONFIG)["preprocessing"], "axis_align": False}
    # Identity is adapter-only bookkeeping, never a model input or pose hint.
    sample = {
        "pc": points,
        "K": K,
        "lidar2cam": np.eye(4),
        "axis_aligned": True,
        "frame_mode": "same",
    }
    if isinstance(image, (str, Path)):
        if not Path(image).is_file():
            raise FileNotFoundError(image)
        sample["img_path"] = str(image)
    else:
        sample["image"] = np.asarray(image)
    adapted = adapt_batch(sample, cfg)
    del adapted["cam2ref"]
    return adapted
