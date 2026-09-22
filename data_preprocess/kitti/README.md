# KITTI odometry preprocessing

Download the KITTI odometry color images, Velodyne point clouds, calibration files,
and poses from the [official KITTI website](https://www.cvlibs.net/datasets/kitti/eval_odometry.php).
KITTI data is subject to its [Creative Commons BY-NC-SA 3.0 terms](https://www.cvlibs.net/datasets/kitti/).
The optional [pykitti toolkit](https://github.com/utiasSTARS/pykitti) is MIT licensed;
the ZIL source license does not grant rights to the dataset.

Extract the download at `data_preprocess/kitti/raw`, or link an existing copy:

```bash
ln -s /path/to/KITTI_odometry data_preprocess/kitti/raw
```

`raw/dataset` must contain `sequences`, `calib`, and `poses`. Install the shared
environment using [data_preprocess/README.md](../README.md), create the `ZIL`
environment using the [root README](../../README.md#installation), then run:

```bash
bash data_preprocess/kitti/preprocess.sh
```

The script prepares and verifies evaluation sequences 09 and 10 under
`data/KITTI_processed/dataset`, activates `ZIL`, and runs the full KITTI benchmark.
On first use it downloads the model from Hugging Face to the standard local cache.
It can be rerun after an interruption and reuses valid output and cached weights.
