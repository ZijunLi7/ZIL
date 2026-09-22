"""Small, stable inference API layered over the research implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .checkpoint import DEFAULT_FILENAME, DEFAULT_MODEL_ID
from .io import load_image, load_intrinsics, load_pointcloud


@dataclass(frozen=True)
class RegistrationResult:
    """A camera pose expressed in the input LiDAR coordinate system.

    ``transform`` is the camera-to-LiDAR pose for column vectors: it maps
    camera-frame points into the LiDAR frame. Translation is measured in metres,
    the LiDAR axes are FLU (x forward, y left, z up), and the camera axes are
    x right, y down, z forward.
    """

    transform: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        matrix = np.asarray(self.transform, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("transform must be a finite 4x4 matrix")
        object.__setattr__(self, "transform", matrix.copy())

    @property
    def rotation(self) -> np.ndarray:
        return self.transform[:3, :3].copy()

    @property
    def translation(self) -> np.ndarray:
        return self.transform[:3, 3].copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "zil.registration.v1",
            "transform": "camera-to-LiDAR pose",
            "convention": "column vectors: p_lidar = R @ p_camera + t",
            "lidar_axes": "x-forward, y-left, z-up",
            "camera_axes": "x-right, y-down, z-forward",
            "translation_units": "meters",
            "matrix": self.transform.tolist(),
            "rotation": self.rotation.tolist(),
            "translation": self.translation.tolist(),
            "diagnostics": self.diagnostics,
        }


class ZIL:
    """High-level facade for loading and running a released ZIL model."""

    def __init__(self, network: Any, *, checkpoint_path: str, device: str):
        self._network = network
        self.checkpoint_path = checkpoint_path
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_MODEL_ID,
        *,
        filename: str = DEFAULT_FILENAME,
        revision: str | None = None,
        device: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        use_bf16_autocast: bool = True,
    ) -> "ZIL":
        """Load a local SafeTensors checkpoint or download one from the Hub.

        The released architecture currently requires an NVIDIA CUDA device due
        to its sparse-convolution backbone.
        """
        import torch

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if torch.device(resolved_device).type != "cuda":
            raise RuntimeError(
                "ZIL inference currently requires a CUDA GPU because its "
                "sparse-convolution backbone has no supported CPU path."
            )

        from .checkpoint import resolve_checkpoint
        from .config import DEFAULT_CONFIG
        from .wrapper import NetworkWrapper

        checkpoint = resolve_checkpoint(
            pretrained_model_name_or_path,
            filename=filename,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        network = NetworkWrapper(
            ckpt_path=str(checkpoint),
            device=resolved_device,
            **DEFAULT_CONFIG["model"],
            use_bf16_autocast=use_bf16_autocast,
        )
        return cls(network, checkpoint_path=str(checkpoint), device=resolved_device)

    def register(
        self,
        image: str | Path | np.ndarray | Any,
        pointcloud: str | Path | np.ndarray,
        intrinsic: str | Path | np.ndarray | dict[str, float] | list[list[float]],
        *,
        seed: int = 42,
        deterministic: bool = False,
    ) -> RegistrationResult:
        """Estimate the camera-to-LiDAR pose for one image and point cloud."""
        from ._inference import prepare_pair, seed_inference

        rgb = load_image(image)
        points = load_pointcloud(pointcloud)
        K = load_intrinsics(intrinsic)

        seed_inference(seed, deterministic)
        data = prepare_pair(rgb, points, K, self._network.config)
        # Model construction consumes random numbers; inference must not depend
        # on how or when the facade was instantiated.
        seed_inference(seed, deterministic)
        raw = self._network.predict(data)
        diagnostics = {
            "seed": seed,
            "deterministic": deterministic,
            **raw.get("diag", {}),
        }
        return RegistrationResult(raw["pred_pose"], diagnostics=diagnostics)
