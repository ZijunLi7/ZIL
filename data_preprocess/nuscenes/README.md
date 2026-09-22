# nuScenes preprocessing

Download the complete nuScenes `v1.0-test` data from the
[official website](https://www.nuscenes.org/nuscenes#download). Use of the data is
subject to the [nuScenes terms](https://www.nuscenes.org/terms-of-use). The
[official devkit](https://github.com/nutonomy/nuscenes-devkit) is Apache-2.0
licensed; the ZIL source license does not grant rights to the dataset.

Place the extracted download at `data_preprocess/nuscenes/raw/test`, or link an
existing root containing `test`:

```bash
ln -s /path/to/nuscenes data_preprocess/nuscenes/raw
```

Install the shared preprocessing environment once by following
[data_preprocess/README.md](../README.md). Follow the [root README](../../README.md#installation)
to create `ZIL`, and run:

```bash
bash data_preprocess/nuscenes/preprocess.sh
```

The script rebuilds the evaluation selection from `v1.0-test`, writes it under
`data/nuscenes_processed`, verifies the output, activates `ZIL`, and runs the full
nuScenes benchmark. On first use it downloads the model from Hugging Face to the
standard local cache. It never modifies the downloaded files and reuses valid output
and cached weights.
