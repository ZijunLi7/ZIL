# KITTI-360 preprocessing

Download KITTI-360 perspective images, raw Velodyne scans, poses, and calibration
from the [official dataset site](https://www.cvlibs.net/datasets/kitti-360/). Access
and use are governed by the [KITTI-360 license](https://www.cvlibs.net/datasets/kitti-360/license.php).
The preprocessing environment installs the official
[KITTI-360 scripts](https://github.com/autonomousvision/kitti360Scripts), whose code
retains its upstream license; the ZIL source license does not grant dataset rights.

Place the extracted data at `data_preprocess/kitti360/raw`, or link it:

```bash
ln -s /path/to/KITTI-360 data_preprocess/kitti360/raw
```

`raw` must directly contain `calibration`, `data_2d_raw`, `data_3d_raw`, and
`data_poses`. Install the shared environment once with
[data_preprocess/install.sh](../install.sh), create the `ZIL` environment using the
[root README](../../README.md#installation), and run:

```bash
bash data_preprocess/kitti360/preprocess.sh
```

The script motion-compensates and prepares drives 0009 and 0010 under
`data/kitti360_processed/test`, verifies the output, activates `ZIL`, and runs the
full KITTI-360 benchmark. On first use it downloads the model from Hugging Face to
the standard local cache. Valid output and cached weights are reused after an interruption.
