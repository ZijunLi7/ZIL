# Dataset preprocessing and evaluation

Run all commands from the ZIL repository root. Create the shared preprocessing
environment once:

```bash
bash data_preprocess/install.sh
```

Download each dataset yourself and place or link it at the location described in its
guide:

- [KITTI](../data_preprocess/kitti/README.md)
- [KITTI-360](../data_preprocess/kitti360/README.md)
- [Lyft](../data_preprocess/lyft/README.md)
- [PandaSet](../data_preprocess/pandaset/README.md)
- [nuScenes](../data_preprocess/nuscenes/README.md)

Run the workflow for the dataset you want to prepare and evaluate:

```bash
bash data_preprocess/kitti/preprocess.sh
bash data_preprocess/kitti360/preprocess.sh
bash data_preprocess/lyft/preprocess.sh
bash data_preprocess/pandaset/preprocess.sh
bash data_preprocess/nuscenes/preprocess.sh
```

Each script preprocesses only that dataset's evaluation split, verifies the generated
files, reuses valid existing output, and runs the complete benchmark in the `ZIL`
environment. On first use, the benchmark downloads `ZijunLi/ZIL` from Hugging Face;
later runs reuse the standard Hugging Face cache (normally
`~/.cache/huggingface/hub/`). Each linked dataset guide gives the required raw-data
location.
