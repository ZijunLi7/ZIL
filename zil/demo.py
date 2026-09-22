"""Optional Gradio UI. The model and preprocessing remain in the main package."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np

from .api import ZIL
from .io import load_intrinsics, load_pointcloud


def camera_frustum(transform: np.ndarray, scale: float = 3.0) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build camera-frustum vertices in LiDAR coordinates."""
    camera_vertices = np.array([
        [0.0, 0.0, 0.0],
        [-0.75, -0.45, 1.0],
        [0.75, -0.45, 1.0],
        [0.75, 0.45, 1.0],
        [-0.75, 0.45, 1.0],
    ], dtype=np.float64) * scale
    homogeneous = np.column_stack([camera_vertices, np.ones(len(camera_vertices))])
    vertices = (np.asarray(transform, dtype=np.float64) @ homogeneous.T).T[:, :3]
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    return vertices, edges


def _frustum_lines(transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vertices, edges = camera_frustum(transform)
    line_xyz = []
    for start, end in edges:
        line_xyz.extend([vertices[start], vertices[end], [np.nan, np.nan, np.nan]])
    return vertices, np.asarray(line_xyz)


def make_scene(
    points: np.ndarray,
    transform: np.ndarray,
    gt_transform: np.ndarray | None = None,
    max_points: int = 60_000,
):
    """Create an interactive Plotly scene with predicted and optional GT poses."""
    import plotly.graph_objects as go

    points = np.asarray(points, dtype=np.float32)
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
        points = points[indices]
    vertices, line_xyz = _frustum_lines(transform)

    # Match the paper-style Viser palette used by the comparison visualizer:
    # a robust height-normalized cyan-to-blue cloud, ZIL orange, and GT green.
    z_values = points[:, 2].astype(np.float64)
    z_low, z_high = np.percentile(z_values, [2.0, 98.0])
    if z_high <= z_low + 1e-8:
        z_high = z_low + 1.0
    predicted_color = "rgb(255, 128, 0)"
    gt_color = "rgb(4, 116, 43)"

    figure = go.Figure()
    figure.add_trace(go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
        name="Input LiDAR", marker={
            "size": 1.4,
            "color": z_values,
            "colorscale": [
                [0.0, "rgb(190, 229, 255)"],
                [1.0, "rgb(0, 145, 255)"],
            ],
            "cmin": z_low,
            "cmax": z_high,
            "showscale": False,
            "opacity": 1.0,
        },
        hovertemplate="x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra></extra>",
    ))
    figure.add_trace(go.Scatter3d(
        x=line_xyz[:, 0], y=line_xyz[:, 1], z=line_xyz[:, 2], mode="lines",
        name="Predicted camera frustum", line={"color": predicted_color, "width": 7},
        hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter3d(
        x=[vertices[0, 0]], y=[vertices[0, 1]], z=[vertices[0, 2]], mode="markers",
        name="Predicted camera origin", marker={"size": 6, "color": predicted_color},
    ))
    if gt_transform is not None:
        gt_vertices, gt_line_xyz = _frustum_lines(gt_transform)
        figure.add_trace(go.Scatter3d(
            x=gt_line_xyz[:, 0], y=gt_line_xyz[:, 1], z=gt_line_xyz[:, 2], mode="lines",
            name="Ground-truth camera frustum", line={"color": gt_color, "width": 7},
            hoverinfo="skip",
        ))
        figure.add_trace(go.Scatter3d(
            x=[gt_vertices[0, 0]], y=[gt_vertices[0, 1]], z=[gt_vertices[0, 2]], mode="markers",
            name="Ground-truth camera origin", marker={"size": 6, "color": gt_color},
        ))
    figure.update_layout(
        template="plotly_white", margin={"l": 0, "r": 0, "t": 34, "b": 0}, height=640,
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font={"color": "#111827"},
        legend={"orientation": "h", "y": 1.03},
        scene={
            "aspectmode": "data",
            "bgcolor": "#ffffff",
            "xaxis": {
                "title": "LiDAR x — forward (m)",
                "backgroundcolor": "#ffffff",
                "gridcolor": "#e5e7eb",
                "zerolinecolor": "#9ca3af",
            },
            "yaxis": {
                "title": "LiDAR y — left (m)",
                "backgroundcolor": "#ffffff",
                "gridcolor": "#e5e7eb",
                "zerolinecolor": "#9ca3af",
            },
            "zaxis": {
                "title": "LiDAR z — up (m)",
                "backgroundcolor": "#ffffff",
                "gridcolor": "#e5e7eb",
                "zerolinecolor": "#9ca3af",
            },
        },
    )
    return figure


_DEMO_MODEL: ZIL | None = None


def load_demo_model(
    model_id: str | None = None,
    *,
    filename: str | None = None,
    device: str | None = None,
) -> ZIL:
    """Load and cache the model used by the demo.

    A ZeroGPU Space calls this once at module initialization so Hugging Face can
    optimize the virtual-CUDA placement before a request receives a real GPU.
    """
    global _DEMO_MODEL
    if _DEMO_MODEL is None:
        _DEMO_MODEL = ZIL.from_pretrained(
            model_id or os.environ.get("ZIL_MODEL_ID", "ZijunLi/ZIL"),
            filename=filename or os.environ.get("ZIL_MODEL_FILENAME", "zil-inference.safetensors"),
            device=device or os.environ.get("ZIL_DEVICE") or None,
        )
    return _DEMO_MODEL


def _uploaded_path(value, kind: str = "file") -> str:
    if isinstance(value, (str, Path)):
        return str(value)
    if hasattr(value, "name"):
        return str(value.name)
    raise ValueError(f"Please upload a {kind}")


def _load_pose(value) -> np.ndarray | None:
    """Load an optional camera-to-LiDAR pose matrix from JSON or NPY."""
    if value is None:
        return None
    path = Path(_uploaded_path(value, "GT pose file")).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".npy":
        matrix = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("matrix", "pose", "camera_to_lidar"):
                if key in payload:
                    payload = payload[key]
                    break
            else:
                raise ValueError(
                    "GT pose JSON must be a raw 4x4 array or contain a "
                    "matrix, pose, or camera_to_lidar field"
                )
        matrix = payload
    else:
        raise ValueError("GT pose must be a .json or .npy file")

    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("GT pose must be a finite 4x4 matrix")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
        raise ValueError("GT pose must have homogeneous bottom row [0, 0, 0, 1]")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3):
        raise ValueError("GT pose rotation must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3):
        raise ValueError("GT pose rotation must have determinant +1")
    return matrix


def _pose_errors(predicted: np.ndarray, ground_truth: np.ndarray) -> tuple[float, float]:
    """Return the benchmark RTE and xzy Euler-sum RRE for two rigid poses."""
    from scipy.spatial.transform import Rotation

    predicted = np.asarray(predicted, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    difference = np.linalg.inv(predicted) @ ground_truth
    rte = float(np.linalg.norm(difference[:3, 3]))
    angles = Rotation.from_matrix(difference[:3, :3]).as_euler("xzy", degrees=True)
    rre = float(np.sum(np.abs(angles)))
    return rte, rre


def _format_pose(transform: np.ndarray) -> str:
    """Format a 4x4 pose as copy-ready JSON without reducing its precision."""
    return json.dumps(np.asarray(transform, dtype=np.float64).tolist(), indent=2)


def _format_pose_summary(
    predicted: np.ndarray,
    ground_truth: np.ndarray | None,
) -> str:
    """Format the two pose errors shown by the demo."""
    if ground_truth is None:
        return "RTE: N/A · RRE: N/A"
    rte, rre = _pose_errors(predicted, ground_truth)
    return f"RTE: {rte:.4f} m · RRE: {rre:.4f}°"


def _example_rows() -> list[list[object]]:
    """Discover redistribution-approved example inputs when provided."""
    root = Path(os.environ.get("ZIL_EXAMPLE_DIR", "examples"))
    rows: list[list[object]] = []
    if not root.is_dir():
        return rows
    directories = [root] if (root / "intrinsics.json").is_file() else sorted(
        path for path in root.iterdir() if path.is_dir()
    )
    for directory in directories:
        images = [path for path in directory.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        clouds = [path for path in directory.iterdir() if path.suffix.lower() in {".npy", ".bin", ".ply", ".pcd"}]
        intrinsics = directory / "intrinsics.json"
        if len(images) != 1 or len(clouds) != 1 or not intrinsics.is_file():
            continue
        K = load_intrinsics(intrinsics)
        gt_candidates = [directory / "gt_pose.json", directory / "gt_pose.npy"]
        gt_pose = next((path for path in gt_candidates if path.is_file()), None)
        rows.append([
            str(images[0]),
            str(clouds[0]),
            float(K[0, 0]),
            float(K[1, 1]),
            float(K[0, 2]),
            float(K[1, 2]),
            str(gt_pose) if gt_pose is not None else None,
        ])
    return rows


def run_demo(image, pointcloud, fx, fy, cx, cy, gt_pose=None):
    if image is None or pointcloud is None:
        raise ValueError("Upload both an image and a point cloud")
    path = _uploaded_path(pointcloud, "point-cloud file")
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    points = load_pointcloud(path)
    gt_transform = _load_pose(gt_pose)
    result = load_demo_model().register(image, points, K)
    summary = _format_pose_summary(result.transform, gt_transform)
    scene = make_scene(points, result.transform, gt_transform)
    return scene, _format_pose(result.transform), summary


def build_demo(predict_fn: Callable | None = None):
    import gradio as gr

    examples = _example_rows()
    defaults = examples[0] if examples else [None, None, 721.5, 721.5, 609.6, 172.9, None]

    logo_path = Path(__file__).resolve().parents[1] / "assets" / "zil_logo.svg"
    logo_uri = "data:image/svg+xml;base64," + base64.b64encode(
        logo_path.read_bytes()
    ).decode("ascii")
    header_html = """
    <style>
      .zil-hero {
        display: flex; flex-direction: column; align-items: center;
        text-align: center; margin: 1.25rem 0 1.15rem;
      }
      .zil-logo {
        width: 340px; max-width: 78vw; height: auto;
        display: block; margin: 0 auto;
      }
      .zil-subtitle {
        margin: .65rem 0 .8rem;
        color: var(--body-text-color, #111827);
        font-size: clamp(1.5rem, 2.4vw, 1.75rem);
        font-weight: 700; letter-spacing: .035em;
        font-family: Arial, Helvetica, sans-serif !important;
        font-variant: normal !important;
        font-variant-caps: normal !important;
        font-feature-settings: "smcp" 0, "c2sc" 0 !important;
        text-transform: none !important;
      }
      .zil-links {
        display: flex; justify-content: center; align-items: center;
        gap: .5rem; flex-wrap: wrap;
      }
      .zil-links a { display: inline-flex; text-decoration: none !important; }
      .zil-links span { display: inline-flex; }
      .zil-links img { display: block; height: 22px; }
      .zil-format-note, .zil-sample-note, .zil-license-note {
        color: var(--body-text-color-subdued, #6b7280);
        font-size: .8rem; line-height: 1.55;
      }
      .zil-format-note {
        width: 100%; margin: .65rem 0 0; text-align: left;
        font-size: .9rem;
      }
      .zil-format-note div { margin: .12rem 0; }
      .zil-format-note .zil-format-title {
        margin-bottom: .3rem; font-size: .95rem; font-weight: 650;
      }
      .zil-format-note code { color: inherit; font-size: .88rem; }
      .zil-sample-note {
        width: 100%; margin: .55rem 0 0; padding: 0;
        color: #6b7280; font-size: .85rem; font-style: italic; text-align: right;
      }
      .zil-pose-code, .zil-pose-code .cm-editor,
      .zil-pose-code .cm-gutters, .zil-pose-code textarea {
        background: #f3f4f6 !important; color: #111827 !important;
      }
      .zil-license-note {
        margin-top: 1.25rem; padding: .9rem .2rem .25rem;
        border-top: 1px solid var(--border-color-primary, #d1d5db); text-align: center;
      }
      .zil-license-note a { color: inherit !important; text-decoration: underline; }
      @media (max-width: 640px) {
        .zil-logo { width: 280px; }
      }
    </style>
    <div class="zil-hero">
      <img class="zil-logo" src="__LOGO_URI__" alt="ZIL logo">
      <div class="zil-subtitle">ZERO-SHOT IMAGE-TO-LIDAR REGISTRATION</div>
      <nav class="zil-links" aria-label="ZIL project links">
        <a href="https://zijunli7.github.io/ZIL/" target="_blank" rel="noopener noreferrer">
          <img src="https://img.shields.io/badge/Project_Page-3A464E?logo=gumtree" alt="Project Page">
        </a>
        <a href="https://huggingface.co/ZijunLi/ZIL" target="_blank" rel="noopener noreferrer">
          <img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Model-F0CD4B?labelColor=666EEE" alt="Hugging Face Model">
        </a>
        <a href="https://github.com/ZijunLi7/ZIL" target="_blank" rel="noopener noreferrer">
          <img src="https://img.shields.io/badge/GitHub-Repository-181717?logo=github&amp;logoColor=white" alt="GitHub Repository">
        </a>
        <a href="https://arxiv.org/pdf/2609.22716" target="_blank" rel="noopener noreferrer">
          <img src="https://img.shields.io/badge/arXiv-2609.22716-b31b1b?logo=arxiv" alt="arXiv:2609.22716">
        </a>
        <a href="https://youtu.be/3ckQcWOTLK0" target="_blank" rel="noopener noreferrer">
          <img src="https://img.shields.io/badge/YouTube-Watch-FF0000?logo=youtube&amp;logoColor=white" alt="Watch the ZIL overview video on YouTube">
        </a>
      </nav>
    </div>
    """.replace("__LOGO_URI__", logo_uri)
    format_html = """
    <div class="zil-format-note">
      <div class="zil-format-title">Input formats</div>
      <div><strong>Image:</strong> RGB <code>.png</code>, <code>.jpg</code>, or <code>.jpeg</code>.</div>
      <div><strong>Point cloud:</strong> <code>.npy</code>, <code>.bin</code>, or ASCII <code>.ply</code>/<code>.pcd</code>; the first three values are XYZ in metres using FLU axes.</div>
      <div><strong>Intrinsics:</strong> <code>fx</code>, <code>fy</code>, <code>cx</code>, <code>cy</code> in pixels.</div>
      <div><strong>Optional GT:</strong> a 4×4 camera-to-LiDAR pose in <code>.npy</code> or <code>.json</code>; it maps camera-frame points into the LiDAR frame.</div>
    </div>
    """
    sample_note_html = """
    <p class="zil-sample-note">*The visualization samples are provided solely for demonstration purposes and non-commercial research.</p>
    """

    with gr.Blocks(title="ZIL · Image-to-LiDAR Registration") as app:
        gr.HTML(header_html)
        with gr.Row():
            with gr.Column(scale=5):
                image = gr.Image(label="RGB image", type="pil", value=defaults[0])
                pointcloud = gr.File(
                    label="LiDAR point cloud",
                    file_types=[".npy", ".bin", ".ply", ".pcd"],
                    value=defaults[1],
                )
                gt_pose = gr.File(
                    label="Optional GT · Pose (camera-to-LiDAR)",
                    file_types=[".json", ".npy"],
                    value=defaults[6],
                )
                with gr.Row():
                    fx = gr.Number(label="fx", value=defaults[2])
                    fy = gr.Number(label="fy", value=defaults[3])
                    cx = gr.Number(label="cx", value=defaults[4])
                    cy = gr.Number(label="cy", value=defaults[5])
                gr.HTML(format_html)
                submit = gr.Button("Register", variant="primary")
                gr.HTML(sample_note_html)
            with gr.Column(scale=7):
                scene = gr.Plot(label="Input cloud + predicted/GT camera poses")
                summary = gr.Textbox(label="Pose summary", interactive=False)
                pose_text = gr.Code(
                    label="Pose (camera-to-LiDAR)",
                    language="json",
                    interactive=False,
                    lines=6,
                    max_lines=8,
                    show_line_numbers=False,
                    buttons=["copy"],
                    elem_classes="zil-pose-code",
                )
        submit.click(
            predict_fn or run_demo,
            inputs=[image, pointcloud, fx, fy, cx, cy, gt_pose],
            outputs=[scene, pose_text, summary],
        )
        if examples:
            gr.Examples(
                examples=examples,
                inputs=[image, pointcloud, fx, fy, cx, cy, gt_pose],
                label="Examples",
            )
        gr.HTML("""
        <footer class="zil-license-note">
          ZIL-original code is licensed under
          <a href="https://huggingface.co/spaces/ZijunLi/ZIL/blob/main/license/LICENSE" target="_blank" rel="noopener noreferrer">Apache-2.0</a>.
          The released checkpoint is provided under CC BY-NC 4.0, subject to applicable
          upstream terms. Vendored third-party components retain their original licenses;
          see the
          <a href="https://huggingface.co/spaces/ZijunLi/ZIL/blob/main/license/THIRD_PARTY_NOTICES.md" target="_blank" rel="noopener noreferrer">third-party notices</a>.
        </footer>
        """)
    return app


def main() -> None:
    build_demo().queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )


if __name__ == "__main__":
    main()
