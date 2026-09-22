# Lyft preprocessing

## Download and place the data

Download the Lyft Level 5 dataset yourself. The
[official Lyft devkit](https://github.com/lyft/nuscenes-devkit) links to the dataset
and its Kaggle competition. Accept the applicable download and dataset terms before
use. The devkit is licensed under
[CC BY-NC-SA 4.0](https://github.com/lyft/nuscenes-devkit/blob/master/license.txt);
the ZIL source license does not grant rights to the dataset.

Place the extracted Kaggle data at `data_preprocess/lyft/raw`, or link an existing
download:

```bash
ln -s /path/to/Lyft data_preprocess/lyft/raw
```

`raw` must directly contain `train_data`, `train_images`, `train_lidar`, and
`train_maps`.

## Run preprocessing and evaluation

Install the shared preprocessing environment once by following
[data_preprocess/README.md](../README.md). Follow the [root README](../../README.md#installation)
to create the `ZIL` environment, then run:

```bash
bash data_preprocess/lyft/preprocess.sh
```

The script organizes the flat download without modifying it, preprocesses and verifies
the Lyft evaluation data, then activates `ZIL` and runs the Lyft benchmark. On first
use it downloads the model from Hugging Face to the standard local cache. It can be
rerun after an interruption and reuses validated output and cached weights.
