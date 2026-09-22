"""Run ZIL on the bundled KITTI example."""

from pathlib import Path

from zil import ZIL


def main() -> None:
    example_dir = Path(__file__).resolve().parent
    model = ZIL.from_pretrained(device="cuda")
    result = model.register(
        image=example_dir / "image.png",
        pointcloud=example_dir / "pointcloud.npy",
        intrinsic=example_dir / "intrinsics.json",
    )
    print(result.transform)


if __name__ == "__main__":
    main()
