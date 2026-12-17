# MyoBench: Benchmarking Surface Electromyography Foundation Models

[![arXiv](https://img.shields.io/badge/arXiv-2611.08199-b31b1b.svg)](https://arxiv.org/abs/2611.08199)

**MyoBench** is an open-source benchmark for evaluating surface EMG (sEMG) models, with a focus on pretrained foundation models. It provides standardised datasets, splits, preprocessing, prediction heads and training pipelines for five downstream tasks (gesture classification, joint angle, joint velocity, force and %MVC regression) across four public datasets, under both intra-session and inter-subject splits. Models can be evaluated under full fine-tuning, linear probing and from-scratch training, which isolates the effect of pretraining from model capacity.

Our paper reports results for three open-source sEMG foundation models (PhysioWave, TinyMyo and NeuroRVQ). You can add and evaluate your own model on the same protocol (see [Evaluate your own model](#evaluate-your-own-model)).


## Overview

| | |
|---|---|
| **Tasks** | Gesture classification, joint angle regression, joint velocity regression, force regression, %MVC regression |
| **Datasets** | NinaPro DB2, NinaPro DB5, EPN-612, UCI-EMG-Gestures |
| **Splits** | Intra-session, inter-session, inter-subject,leave-one-subject-out |
| **Tuning** | Full fine-tuning, linear probing, from-scratch |
| **Models evaluated in the paper** | PhysioWave, TinyMyo, NeuroRVQ |

## Key findings

In our evaluation of three sEMG foundation models:

- **Cross-subject generalisation is the main challenge.** Intra-session scores substantially overstate performance on unseen subjects, especially for regression and high class-count gesture classification.
- **NeuroRVQ performed best overall,** with the highest or joint-highest full fine-tuning score in 13 of 14 settings.
- **Pretraining gives modest, inconsistent gains,** which shrink under inter-subject evaluation and are negligible for inter-subject regression.

See the paper for full results and protocol details.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

chmod +x setup.sh
./setup.sh
python -m scripts.main +experiment=gesture_classification
```

Requires Python 3.12. To use conda instead:

```bash
conda create --name myo-bench python==3.12
conda activate myo-bench
pip install -r requirements.txt
```

## Data setup

All datasets are (optionally) downloaded and converted to a standardised HDF5 format. The `HDF5_ROOT` environment variable can optionally be used to define where datasets are stored.

```bash
# Set the dataset root
export HDF5_ROOT="./data"

# Download and convert datasets:

# NinaPro DB5
python -m scripts.datasets.ninapro_db5 --download_data --segment_gestures

# NinaPro DB2
python -m scripts.datasets.ninapro_db2 --download_data --segment_gestures

# EPN-612
python -m scripts.datasets.epn612 --download_data --segment_gestures

# UCI-EMG
python -m scripts.datasets.uci_emg --download_data
```

Alternatively, the location of the original and converted datasets can be specified as command line arguments.

### Command line arguments

- `--dataset_dir`: The directory the dataset is saved in, or the directory to download to if `--download_data` is present.
- `--download_data`: If present, the original dataset is downloaded and saved to `dataset_dir`, or to `${HDF5_ROOT}/<dataset_name>` if `--dataset_dir` is not specified.
- `--output_dir`: Directory to store the converted `.hdf5` dataset. If absent, defaults to `dataset_dir`.
- `--segment_gestures`: Segment the original dataset by gesture label (NinaPro DB5 and EPN-612).
- `--include_rest`: Segment and include the rest period between gestures as a "no_gesture" labelled signal (NinaPro DB5 only).

## Download pretrained models

```bash
python -m scripts.download_checkpoints
```

## Run experiments

Experiments are configured with [Hydra](https://hydra.cc/). Each task has its own config under `configs/experiment/`, which runs a full sweep for that task (all models, datasets, splits, tuning strategies and seeds). Each run writes its config and test metrics to `experiments/<run>/`.

**Single GPU**
```bash
python -m scripts.main +experiment=gesture_classification
```

**Multi-GPU**
```bash
python -m torch.distributed.run --nproc_per_node=4 -m scripts.main +experiment=gesture_classification
```

Replace `gesture_classification` with the config for the task you want to run.


## Evaluate your own model

MyoBench can evaluate any PyTorch model under the same splits, preprocessing, linear head and training pipeline used for the paper's results.

1. **Add the model** to `src/models/` as `my_encoder.py` (or a package), containing a class `MyEncoder`. The file name must match `model.fm.name` in the config, and the class name is that name without underscores.
2. **Match the interface.** `forward` takes `(B, C, T)` and returns per-patch embeddings `(B, C', N, D)`. Add `load_checkpoint(self, path)` to load your pretrained weights.
3. **Add a config** at `configs/model/my_encoder.yaml`, copying an existing one. It sets the model parameters, `sample_rate` and preprocessing.
4. **Run it** on a task:
   ```bash
   python -m scripts.main +experiment=gesture_classification model=my_encoder dataset=epn612
   ```
   To include it in the full sweep, add it to the `model:` list in the sweeper block of `configs/experiment/*.yaml`.

Full-finetuning, linear-probing and from-scratch runs use the same code path, so you get the pretraining ablation without extra work. See [`src/models/README.md`](src/models/README.md) for the full guide, including the interface details, a worked example and a checklist for comparable results.


## Releases

- **v1.0.0:** MyoBench (full benchmark)
- **v0.1.0:** Workshop version, presented at the NeurIPS 2026 Brain & Body Foundation Models Workshop

## Citation

```bibtex
@misc{raftery2026myobench,
      title={MyoBench: Benchmarking Surface Electromyography Foundation Models},
      author={William Raftery and Pranav Mamidanna and Konstantinos Barmpas and Stefanos Zafeiriou and Dario Farina},
      year={2026},
      eprint={2611.08199},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.08199},
}
```

## License & acknowledgments

This repository is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License](LICENSE).

### Model & data attributions

* **NeuroRVQ:** Code adapted from the original implementation under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
* **PhysioWave & TinyMyo:** Implementations included/adapted under their original open-source licenses (MIT / Apache 2.0).
* **Datasets:** Downloaded and processed via scripts under their respective licenses (e.g., NinaPro DB5, EPN-612, and UCI-EMG under CC BY 4.0).