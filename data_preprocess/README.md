# Dataset preprocessing environment

All dataset preprocessors share one CPU environment. Install Miniconda or Anaconda,
then run this command once from the ZIL repository root:

```bash
bash data_preprocess/install.sh
```

This creates or updates the Conda environment named `preprocess`. Follow the guide for
[KITTI](kitti/README.md), [KITTI-360](kitti360/README.md), [nuScenes](nuscenes/README.md),
[PandaSet](pandaset/README.md), or [Lyft](lyft/README.md).

Each dataset workflow switches to the `ZIL` environment for evaluation. On first use,
the released `ZijunLi/ZIL` checkpoint is downloaded to the standard Hugging Face cache;
later runs reuse the cached file.
