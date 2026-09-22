"""Validated LiDAR-to-FLU rotation lookup for the five released dataset adapters."""

from __future__ import annotations

import os
import threading
from typing import Dict, Optional

import numpy as np

try:
    import yaml
except ImportError as exc:  # pragma: no cover - PyYAML is a project dep.
    raise ImportError(
        "PyYAML is required for zil.data.lidar_axis_align. "
        "pip install pyyaml"
    ) from exc


_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
DEFAULT_CONFIG_PATH = os.path.join(
    _REPO_ROOT, "zil", "data", "lidar_axis_align.yaml"
)

_LOCK = threading.Lock()
_CACHE: Optional[Dict[str, np.ndarray]] = None
_CACHE_PATH: Optional[str] = None


def _validate_rotation(name: str, R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(
            f"lidar_axis_align[{name}]: R must be shape (3,3), got {R.shape}"
        )
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-5):
        raise ValueError(
            f"lidar_axis_align[{name}]: R is not orthogonal "
            f"(R @ R.T - I norm = {np.linalg.norm(R @ R.T - np.eye(3)):.3e})"
        )
    det = float(np.linalg.det(R))
    if abs(det - 1.0) > 1e-5:
        raise ValueError(
            f"lidar_axis_align[{name}]: R is not a proper rotation "
            f"(det = {det:.6f}, expected +1; reflections are not supported "
            "because they would invert chirality)"
        )
    return R


def _load_config(config_path: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Read the YAML file once and cache the parsed (validated) matrices."""
    global _CACHE, _CACHE_PATH
    path = config_path or DEFAULT_CONFIG_PATH
    with _LOCK:
        if _CACHE is not None and _CACHE_PATH == path:
            return _CACHE
        if not os.path.exists(path):
            # Missing config -> treat every dataset as identity; print once.
            print(
                f"[lidar_axis_align] config not found at {path}; "
                "defaulting to identity for every dataset.",
                flush=True,
            )
            _CACHE = {}
            _CACHE_PATH = path
            return _CACHE
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        cache: Dict[str, np.ndarray] = {}
        for name, value in raw.items():
            cache[str(name)] = _validate_rotation(str(name), value)
        _CACHE = cache
        _CACHE_PATH = path
        return _CACHE




def get_alignment_matrix(dataset_label: str) -> np.ndarray:
    """Return the 3x3 rotation matrix that maps ``dataset_label``'s raw
    LiDAR frame to the unified FLU frame.

    Datasets that are not listed in the config get the identity matrix,
    so adding a new dataset that already follows the FLU convention is
    a no-op until you opt in by adding an entry.
    """
    cfg = _load_config()
    R = cfg.get(str(dataset_label), None)
    if R is None:
        return np.eye(3, dtype=np.float64)
    return R
