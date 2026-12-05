<div align="center">

# ZIL: Zero-shot Image-to-LiDAR Registration

**A foundation model for zero-shot, non-synchronized image-to-LiDAR registration**

Zijun Li<sup>1</sup> · Xiaotian Sun<sup>1</sup> · Xuelun Shen<sup>1</sup> ·
Yao Dai<sup>1</sup> · Sheng Ao<sup>1</sup> · Yangyang Shi<sup>2</sup> ·
Jakob Engel<sup>2</sup><br>
Zhipeng Cai<sup>2,†</sup> · Cheng Wang<sup>1,†</sup>

<sup>1</sup>Xiamen University &nbsp;&nbsp; <sup>2</sup>Meta &nbsp;&nbsp;
<sup>†</sup>Corresponding authors

<br>

<a href="https://youtu.be/3ckQcWOTLK0">
  <img src="docs/assets/video-preview.webp" width="70%" alt="Watch the ZIL overview video on YouTube">
</a>

<br>

<a href="https://zijunli7.github.io/ZIL/"><img src="https://img.shields.io/badge/Project_Page-3A464E?logo=gumtree" alt="Project Page"></a>
<a href="https://arxiv.org/pdf/2609.22716"><img src="https://img.shields.io/badge/arXiv-2609.22716-b31b1b?logo=arxiv" alt="arXiv:2609.22716"></a>
<img src="https://img.shields.io/badge/AAAI-accepted-12386b" alt="AAAI accepted">
<a href="https://huggingface.co/ZijunLi/ZIL"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Model-F0CD4B?labelColor=666EEE" alt="Hugging Face Model"></a>
<a href="https://huggingface.co/spaces/ZijunLi/ZIL"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Demo-F0CD4B?labelColor=666EEE" alt="Hugging Face Demo"></a>
<a href="https://github.com/ZijunLi7/ZIL/stargazers"><img src="https://img.shields.io/github/stars/ZijunLi7/ZIL?style=social" alt="GitHub Repo stars"></a>

<a href="https://en.xmu.edu.cn"><img src="https://img.shields.io/badge/XMU-183F9D?logo=Google%20Scholar&logoColor=white" alt="XMU"></a>
<a href="https://www.meta.com"><img src="https://img.shields.io/badge/Meta-0467DF?logo=meta&logoColor=white" alt="Meta"></a>

</div>

## 📌 Summary

ZIL is a unified model for non-synchronized image-to-LiDAR registration, designed to generalize to unseen outdoor scenes without fine-tuning. It is trained on seven public datasets comprising approximately 1.4M unique LiDAR frames. A single checkpoint is evaluated across two in-domain and three zero-shot benchmarks, reducing the previous-best translation and rotation errors by up to 87% and 76%, respectively.

## 📰 News

- **2026-12:** ZIL was accepted to the AAAI Conference on Artificial Intelligence.
- **2026-09:** Inference and data-processing code, the public package API,
  Hugging Face model weights, and the demo Space are available. Training code
  will be released once it is ready.

## 🧩 Overview

<p align="center">
  <img src="assets/method-overview.png" width="100%" alt="ZIL architecture overview">
</p>

The repository currently provides the pose-only inference path, dataset
preprocessing, and benchmark evaluation. The complete training implementation
will be released once it is ready.

## 📊 Results

The following values are reported in the current manuscript using one ZIL model.
RTE is relative translation error in metres, RRE is relative rotation error in
degrees, and RR is registration recall under RTE < 2 m and RRE < 5°. The same
[benchmark profile](configs/benchmark.json),
[model weights](#-model-weights), and [evaluation guide](docs/inference.md)
define the public reproduction path.

### In-domain

| Dataset | RTE (m) ↓ | RRE (°) ↓ | RR (%) ↑ |
| --- | ---: | ---: | ---: |
| KITTI | **0.39 ± 0.46** | **1.08 ± 2.95** | **97.5** |
| nuScenes | **0.57 ± 1.03** | **0.88 ± 2.17** | **95.8** |

### Zero-shot

The three datasets below are held out from registration training, fine-tuning,
validation, checkpoint selection, and hyperparameter tuning.

| Dataset | RTE (m) ↓ | RRE (°) ↓ | RR (%) ↑ |
| --- | ---: | ---: | ---: |
| KITTI-360 | **0.53 ± 0.81** | **1.93 ± 8.76** | **96.9** |
| Lyft | **0.63 ± 0.60** | **0.77 ± 0.38** | **98.3** |
| PandaSet | **0.67 ± 0.40** | **1.60 ± 0.36** | **98.6** |

## ✅ Release status

- ✅ Evaluation Code
- ✅ Dataset Processing Code
- ⏳ Training Code (coming soon)

## ⚙️ Installation

Create or update the `ZIL` Conda environment with one command:

```bash
bash install.sh
```

Alternatively, install ZIL as a Python package in an existing compatible
CUDA 12.4 environment. Install PyTorch first so FlashAttention can find it
during the package build:

```bash
python -m pip install \
  torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install packaging==26.0 ninja==1.13.0 wheel==0.45.1 setuptools==69.5.1
python -m pip install --no-build-isolation "git+https://github.com/ZijunLi7/ZIL.git"
# or, for development
python -m pip install --no-build-isolation -e .
```


## 🤗 Model Weights

The encoder, decoder, and pose-head weights are hosted on
[Hugging Face](https://huggingface.co/ZijunLi/ZIL) as
`zil-inference.safetensors`. `ZIL.from_pretrained(...)` downloads and caches the
file automatically in the standard Hugging Face cache (normally
`~/.cache/huggingface/hub/`). A local SafeTensors path or a directory containing it
also works.

## 🚀 Inference
### Dataset benchmarks

Follow the [dataset preprocessing and evaluation guide](docs/inference.md) to install
the shared preprocessing environment and run a dataset benchmark. The preprocessing
scripts download the model on first use and reuse the Hugging Face cache afterwards.

### Python API

From the repository root, register the bundled KITTI demonstration image against
its unaligned FLU point cloud:

The four input files in `examples/` are copied unchanged from the KITTI cross-frame
validation sample. They are provided solely for non-commercial research and
demonstration purposes.

```python
from zil import ZIL

model = ZIL.from_pretrained(device="cuda")
result = model.register(
    image="examples/image.png",
    pointcloud="examples/pointcloud.npy",
    intrinsic="examples/intrinsics.json",
)
print(result.transform)
print(result.rotation, result.translation)
```

The standalone script `python examples/basic_inference.py` runs on the same files.

Images may be paths, PIL images, or NumPy arrays. Point clouds may be NumPy
arrays, `.npy`, float32 `.bin`, or ASCII `.ply`/`.pcd` files. For point-cloud
arrays with additional channels, only the first three columns are used as XYZ.
Raw `.bin` inputs use the common `(x, y, z, intensity)` float32 layout.
Intrinsics may be a 3 × 3 array, `.npy`, or JSON containing either `matrix` or
`fx`, `fy`, `cx`, and `cy`. Input points must be in metres with FLU axes (x forward, y left, z up). Camera
coordinates use x right, y down, z forward.

The result is a `RegistrationResult`. Its `transform` is the 4 × 4
camera-to-LiDAR pose for column vectors: it maps camera-frame points into the
LiDAR frame, with translation in metres.

### CLI

```bash
zil-register \
  --image examples/image.png \
  --pointcloud examples/pointcloud.npy \
  --intrinsics examples/intrinsics.json \
  --output examples/pose-result.json
```

### Gradio demo

Install the optional UI dependencies and run locally from the repository root.
The bundled KITTI sample is preloaded when `ZIL_EXAMPLE_DIR=examples`:

```bash
python -m pip install --no-build-isolation -e ".[demo]"
ZIL_EXAMPLE_DIR=examples ZIL_MODEL_ID=ZijunLi/ZIL python -m zil.demo
```


## 📝 Citation

If you find ZIL useful, please cite our [paper](https://arxiv.org/pdf/2609.22716):

```bibtex
@article{li2026zil,
  title={ZIL: Zero-shot Image-to-LiDAR Registration},
  author={Li, Zijun and Sun, Xiaotian and Shen, Xuelun and Dai, Yao and Ao, Sheng and Shi, Yangyang and Engel, Jakob and Cai, Zhipeng and Wang, Cheng},
  journal={arXiv preprint arXiv:2609.22716},
  year={2026}
}
```

## 📬 Contact

If you find ZIL useful or have suggestions for improving it, please contact
[Zijun Li](mailto:lizijun@stu.xmu.edu.cn).

## 🙏 Acknowledgements

ZIL contains or adapts components from VGGT, Pi3, Naver/CroCo, and Utonia. Their
licenses and required attributions are collected in
[THIRD_PARTY_NOTICES.md](license/THIRD_PARTY_NOTICES.md).

## 📄 License

ZIL is a mixed-license research candidate. ZIL-original source code is released under
[Apache-2.0](license/LICENSE). Incorporated source retains its applicable upstream
license; see [THIRD_PARTY_NOTICES.md](license/THIRD_PARTY_NOTICES.md).

The currently distributed inference checkpoint is released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), including the
non-commercial restrictions inherited from its VGGT-1B and Utonia initialization.
The [model-weight notices](license/THIRD_PARTY_NOTICES.md#model-weights) describe the
applicable upstream terms.
