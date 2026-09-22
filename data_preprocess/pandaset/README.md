# PandaSet preprocessing

## Download and place the data

Download and extract PandaSet yourself. Start with the
[official PandaSet devkit instructions](https://github.com/scaleapi/pandaset-devkit).
If obtaining the data is difficult, see
alternative hf copies:
[georghess/pandaset](https://huggingface.co/datasets/georghess/pandaset).

**License:** read and accept the original
[PandaSet terms](https://scale.com/open-av-datasets/pandaset) and the license included
with your download. ZIL does not redistribute or license the dataset. Preserve its
original attribution and license files. The
[official devkit uses Apache-2.0](https://github.com/scaleapi/pandaset-devkit/blob/master/LICENSE.md),
which is separate from the dataset terms.

Extract `pandaset.zip`. From the ZIL repository root, place the extracted dataset at
`data_preprocess/pandaset/raw`, or link the directory containing its sequences:

```bash
ln -s /path/to/extracted/pandaset data_preprocess/pandaset/raw
```

`raw` must directly contain the downloaded PandaSet sequence directories (for
example, `003/`) and their original `LICENSE.txt` files. The script reads the raw
data without modifying it and writes processed data to `data/pandaset_processed`.

## Run preprocessing and evaluation

Install the shared preprocessing environment once by following
[data_preprocess/README.md](../README.md). Follow the [root README](../../README.md#installation)
to create the `ZIL` environment, then run:

```bash
bash data_preprocess/pandaset/preprocess.sh
```

The script activates `preprocess`, preprocesses and verifies the data, then activates
`ZIL` and runs the PandaSet benchmark. On first use it downloads the model from
Hugging Face to the standard local cache. It can be rerun after an interruption and
reuses validated output and cached weights.
