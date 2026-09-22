"""Dependency-light parsers for ZIL's public inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def load_image(value: str | Path | np.ndarray | Image.Image) -> np.ndarray:
    """Return an RGB uint8 image as ``H x W x 3``."""
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        array = np.asarray(Image.open(path).convert("RGB"))
    elif isinstance(value, Image.Image):
        array = np.asarray(value.convert("RGB"))
    else:
        array = np.asarray(value)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        if array.ndim != 3 or array.shape[2] not in (3, 4):
            raise ValueError("image must have shape HxW, HxWx3, or HxWx4")
        array = array[..., :3]
        if np.issubdtype(array.dtype, np.floating):
            if not np.isfinite(array).all():
                raise ValueError("image contains non-finite values")
            if array.size and float(array.max()) <= 1.0:
                array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _validate_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("pointcloud must contain an Nx3 (or wider) array")
    points = np.asarray(points[:, :3], dtype=np.float32)
    if len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("pointcloud must contain at least four finite XYZ points")
    return np.ascontiguousarray(points)


def _load_ascii_ply(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        header: list[str] = []
        vertex_properties: list[str] = []
        reading_vertex_properties = False
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("invalid PLY: missing end_header")
            text = line.decode("ascii", errors="strict").strip()
            header.append(text)
            if text.startswith("element "):
                reading_vertex_properties = text.startswith("element vertex ")
            elif reading_vertex_properties and text.startswith("property "):
                vertex_properties.append(text.split()[-1])
            if text == "end_header":
                break
        if "format ascii 1.0" not in header:
            raise ValueError("only ASCII PLY point clouds are supported")
        try:
            count = int(next(x.split()[2] for x in header if x.startswith("element vertex ")))
        except (StopIteration, ValueError, IndexError) as exc:
            raise ValueError("invalid PLY vertex declaration") from exc
        try:
            xyz = [vertex_properties.index(axis) for axis in ("x", "y", "z")]
        except ValueError as exc:
            raise ValueError("PLY must define x, y, and z vertex properties") from exc
        rows = []
        for _ in range(count):
            values = handle.readline().decode("ascii", errors="strict").split()
            if len(values) < len(vertex_properties):
                raise ValueError("PLY ended before all vertices were read")
            rows.append([float(values[i]) for i in xyz])
    return np.asarray(rows, dtype=np.float32)


def _load_ascii_pcd(path: Path) -> np.ndarray:
    with path.open("r", encoding="ascii") as handle:
        fields: list[str] | None = None
        data_ascii = False
        rows: list[list[float]] = []
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            key, values = parts[0], parts[1:]
            key_upper = key.upper()
            if not data_ascii:
                if key_upper == "FIELDS":
                    fields = values
                elif key_upper == "DATA":
                    if not values or values[0].lower() != "ascii":
                        raise ValueError("only ASCII PCD point clouds are supported")
                    data_ascii = True
                continue
            if fields is None:
                raise ValueError("PCD is missing FIELDS")
            try:
                rows.append([float(parts[fields.index(axis)]) for axis in ("x", "y", "z")])
            except (ValueError, IndexError) as exc:
                raise ValueError("PCD must contain x, y, and z fields") from exc
    if not data_ascii:
        raise ValueError("PCD is missing a DATA ascii declaration")
    return np.asarray(rows, dtype=np.float32)


def load_pointcloud(value: str | Path | np.ndarray) -> np.ndarray:
    """Load XYZ points from an array, NPY, BIN, or ASCII PLY/PCD file."""
    if not isinstance(value, (str, Path)):
        return _validate_points(np.asarray(value))

    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        points = np.load(path, allow_pickle=False)
    elif suffix == ".bin":
        flat = np.fromfile(path, dtype=np.float32)
        if flat.size % 4:
            raise ValueError(
                "BIN point clouds must store four float32 values per point "
                "(x, y, z, intensity)"
            )
        points = flat.reshape(-1, 4)
    elif suffix == ".ply":
        points = _load_ascii_ply(path)
    elif suffix == ".pcd":
        points = _load_ascii_pcd(path)
    else:
        raise ValueError("supported point-cloud formats: .npy, .bin, ASCII .ply, ASCII .pcd")
    return _validate_points(points)


def load_intrinsics(value: str | Path | np.ndarray | dict[str, Any] | list[Any]) -> np.ndarray:
    """Load a pinhole camera matrix from an array, NPY, or JSON file/object."""
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix.lower() == ".npy":
            value = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
        else:
            raise ValueError("intrinsics file must be .npy or .json")
    if isinstance(value, dict):
        if "matrix" in value:
            value = value["matrix"]
        else:
            try:
                value = [
                    [value["fx"], 0.0, value["cx"]],
                    [0.0, value["fy"], value["cy"]],
                    [0.0, 0.0, 1.0],
                ]
            except KeyError as exc:
                raise ValueError("intrinsics JSON needs matrix or fx/fy/cx/cy") from exc
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("intrinsic must be a finite 3x3 matrix")
    if matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.allclose(matrix[2], [0, 0, 1]):
        raise ValueError("intrinsic must be a calibrated pinhole camera matrix")
    return matrix
