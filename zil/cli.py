"""Command-line interface for the public ZIL API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import ZIL
from .checkpoint import DEFAULT_FILENAME, DEFAULT_MODEL_ID


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Register one RGB image to a LiDAR point cloud")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID or local SafeTensors path (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument("--image", required=True, help="JPEG/PNG image")
    parser.add_argument("--pointcloud", required=True, help="NPY, BIN, or ASCII PLY/PCD point cloud")
    parser.add_argument("--intrinsics", required=True, help="NPY/JSON camera intrinsics")
    parser.add_argument("--output", default="zil-result.json")
    parser.add_argument("--device", default=None, help="CUDA device, e.g. cuda or cuda:0")
    parser.add_argument("--filename", default=DEFAULT_FILENAME)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--fp32", action="store_true", help="Disable BF16 autocast")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite {output}; pass --overwrite to replace it")
    model = ZIL.from_pretrained(
        args.model,
        filename=args.filename,
        device=args.device,
        use_bf16_autocast=not args.fp32,
    )
    result = model.register(
        args.image,
        args.pointcloud,
        args.intrinsics,
        seed=args.seed,
        deterministic=args.deterministic,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
