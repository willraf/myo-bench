# Adding a model to MyoBench

Any PyTorch model can be evaluated on MyoBench, as long as it follows the conventions below. There are two kinds:

- **Foundation models (FMs)**: an encoder that outputs per-patch embeddings. MyoBench wraps it with a linear prediction head, so every FM is evaluated with the same head, pooling and training pipeline. All three models in the paper (PhysioWave, TinyMyo, NeuroRVQ) work this way.
- **Supervised models** (experimental): a network that maps a signal directly to predictions. See [Supervised models](#supervised-models-experimental).

**Adding an FM takes three steps:**

1. Put the model in `src/models/` (a single file, or a package directory).
2. Add a config under `configs/model/`.
3. Add the config name to the sweep in `configs/experiment/*.yaml`.

---

## 1. Where the model lives and how it is found

The model is looked up from the name in the config:

```
cfg.model.fm.name = "my_encoder"   →   imports src.models.my_encoder   →   finds class MyEncoder
```

Rules:

- The module `src/models/<name>.py` (or package `src/models/<name>/`) must match `cfg.model.fm.name` exactly.
- It must contain a class whose name equals `<name>` with underscores removed, ignoring case. `my_encoder` → `MyEncoder` (`MYENCODER` also works). **The class name itself must not contain underscores** (`My_Encoder` is not found).
- Other classes in the same file are ignored, so helper modules can live alongside the model.
- For a package, `__init__.py` must import the class so it is visible on the package: `from .impl import MyEncoder`. Helper files and subfolders (like `physiowave/`) can sit next to a model file or inside a model package.
- The class must be an `nn.Module`.

---

## 2. Foundation model contract

### Forward pass

```python
tokens = fm(x)      # x: (B, C, T)  →  tokens: (B, C', N, D)
```

| Symbol | Meaning |
|---|---|
| `B` | batch size |
| `C` | input channels |
| `T` | input samples (`window_duration × sample_rate`) |
| `C'` | output channels: `C` if the model keeps per-channel tokens, `1` if it collapses channels |
| `N` | temporal tokens (typically `T / patch_length`) |
| `D` | embedding dimension |

If your model collapses channels, a `(B, N, D)` output is also accepted and treated as `C' = 1`. All other output shapes fail.

Shapes for the three included models on an 8-channel dataset (EPN-612):

| Model | Input `(B, C, T)` | Output `(B, C', N, D)` |
|---|---|---|
| TinyMyo | `(B, 8, 2000)` | `(B, 8, 100, 192)` |
| PhysioWave | `(B, 8, 2000)` | `(B, 8, 31, 1024)` |
| NeuroRVQ | `(B, 8, 1000)` | `(B, 8, 5, 800)` |

The forward pass must accept the exact window length and channel count of every dataset, because the head is built from a dummy input of that size. Return embeddings only. The pretraining decoder, classification heads and masking logic should not run in `forward`, and the model should not apply any final prediction head.

### Loading pretrained weights

```python
def load_checkpoint(self, path: Path) -> None:
    ...
```

The method must load the released checkpoint into the model. Details:

- It is called once, right after construction, with `path = cfg.model.fm.checkpoint`, and **only when the run uses pretrained weights**. In from-scratch runs it is never called, so the constructor must leave the model with a sensible random initialisation.
- If the checkpoint file does not exist the run stops with `FileNotFoundError`.
- Existing models use `load_state_dict(..., strict=False)`, which silently ignores any mismatch. We recommend logging `missing_keys` and `unexpected_keys` in your implementation, so you can tell if the weights actually loaded.
- Handle any format quirks of the release (key prefixes such as `model.`, `.safetensors` or `torch.load` files, nested `model_state_dict`) inside this method.

### Constructor and config

`setup_model` builds the model from the config in one of two ways:

| Your `__init__` signature | What is passed |
|---|---|
| has an argument named `cfg` | the whole `cfg.model.fm` section as one config object |
| anything else | every key in `cfg.model.fm` as a keyword argument, except `name` and `checkpoint` |

With keyword arguments, **every key under `model.fm` must be accepted by the constructor**. A key it doesn't have fails with `TypeError: ... unexpected keyword argument`. Put parameters the constructor doesn't use under a different key, or remove them. Dataclass-style models work, since the fields become the constructor arguments.

### What the wrapper adds

`BioFMWrapper` (`bio_fm_wrapper.py`) takes your tokens and does the rest:

```
tokens (B, C', N, D) → pooling → LayerNorm → Linear head → predictions
```

It also builds the head by running one dummy forward pass of shape `(1, num_channels, int(window_duration × sample_rate))`, in eval mode, so it learns `C'`, `N` and `D` from your model. The wrapper config provides:

| Key | Meaning |
|---|---|
| `n_outputs` | number of classes or regression targets (usually `${data.num_gestures}`) |
| `pooling_type` | how tokens are aggregated (below) |
| `num_channels` | channels used for the dummy input (usually `${data.num_channels}`; PhysioWave uses its own `in_channels`, as it resamples channels internally) |
| `sample_rate` | the model's sample rate, usually `${model.sample_rate}` |
| `window_duration` | window length in seconds, `${data.window_duration}` |
| `finetune_spacial_embedding` | during frozen-backbone runs, also train `fm.pos_embed` (see below) |

**Pooling types.** The benchmark's main results use `mean`.

| `pooling_type` | Aggregation | Head input |
|---|---|---|
| `mean` | mean over channels and time | `D` |
| `chan_concat_time_mean` | concatenate channels, mean over time | `C'·D` |
| `time_concat_chan_mean` | concatenate time, mean over channels | `N·D` |
| `attention_pool` | learned query attends over all tokens | `D` |

(`chan_mean`, `time_mean`, `chan_concat` and `time_concat` keep a token dimension and return one prediction per token, which are interpolated back to the window length. These are for sequence-style tasks.) An unknown name raises `ValueError: Unknown pooling type`.

### Fine-tuning strategies

Strategies are set in the task config, not in your model:

| `from_scratch` | `freeze_backbone` | Strategy |
|---|---|---|
| False | False | **Full fine-tuning**: pretrained weights, everything trained |
| True | False | **From-scratch**: random initialisation, everything trained |
| False | True | **Linear probing**: pretrained weights, only head trained |

When `freeze_backbone` is true, all parameters are frozen except the head, its `LayerNorm`, any attention-pooling parameters, and (if `finetune_spacial_embedding: True`) `fm.pos_embed`. Setting that flag to `True` requires your model to have a `pos_embed` attribute, so leave it `False` unless it does.

The model also runs under mixed precision (`use_amp: True`) and with DDP for multi-GPU, so it should work in `bfloat16`/`float16` and use all of its parameters in `forward`.

---

## 3. The model config

Create `configs/model/<anything>.yaml` (the file name is what you pass as `model=`, and doesn't need to match the model name). Use the existing configs as a template.

```yaml
# @package _global_
model:
  # Where the fine-tuned model is saved by the run. Keep as is.
  checkpoint: experiments/${experiment.name}/train/checkpoints/best_model.pt
  # Sample rate (Hz) the model expects. The "resample" transform targets this.
  sample_rate: 1000

  fm:
    name: my_encoder                              # module name, see section 1
    checkpoint: pretrained_models/MyEncoder/weights.pt   # passed to load_checkpoint()
    in_chans: ${data.num_channels}                # remaining keys go to __init__
    embed_dim: 128
    patch_size: 20

  wrapper:
    n_outputs: ${data.num_gestures}
    pooling_type: mean
    finetune_spacial_embedding: False
    num_channels: ${data.num_channels}
    sample_rate: ${model.sample_rate}
    window_duration: ${data.window_duration}

# Preprocessing for this model (see below)
data:
  transforms:
    train:
      - ${transforms.standardise}
      - ${transforms.band_pass}
      - ${transforms.min_max_normalise}
      - ${transforms.resample}
      - ${transforms.random_scale}
      - ${transforms.channel_dropout}
    val:
      - ${transforms.standardise}
      - ${transforms.band_pass}
      - ${transforms.min_max_normalise}
      - ${transforms.resample}
    test: ${data.transforms.val}
```

Notes:

- **`model.checkpoint` vs `model.fm.checkpoint`**: the first is the output of your fine-tuning run, the second is the pretrained weights you load.
- **Preprocessing lives in the model config.** Each model chooses its filtering, normalisation and target sample rate. Transforms are defined in `configs/transforms/transforms.yaml`, and `resample` converts the dataset's rate to `model.sample_rate`. Everything else (splits, windowing, augmentation, head, training schedule) is shared across models. If you pick a different preprocessing pipeline from the original paper's, say so when reporting results.
- **Window length is fixed by `sample_rate`.** `T = window_duration × sample_rate` samples reach your model, so any size your model hard-codes (like TinyMyo's `img_size`) must match.
- **Dataset-specific values** come from `configs/dataset/*.yaml` through the `${data.*}` interpolations. Don't hard-code channel counts or class numbers.

---

## 4. Minimal example

`src/models/my_encoder.py`:

```python
import logging
from pathlib import Path

import torch
from torch import nn


class MyEncoder(nn.Module):
    """Toy patch encoder: (B, C, T) -> (B, C, N, D)."""

    def __init__(self, in_chans: int, embed_dim: int = 128, patch_size: int = 20):
        super().__init__()
        self.patch_size = patch_size
        self.embed = nn.Linear(patch_size, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        N = T // self.patch_size
        x = x[..., : N * self.patch_size].reshape(B, C, N, self.patch_size)
        return self.embed(x)                                   # (B, C, N, D)

    def load_checkpoint(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu")
        result = self.load_state_dict(state, strict=False)
        logging.info(f"missing: {result.missing_keys}, unexpected: {result.unexpected_keys}")
```

Use the config from section 3, then run the check below before launching anything long.

### Check your model before running a sweep

```python
import torch
from omegaconf import OmegaConf
from src.models import setup_model
from src.models.bio_fm_wrapper import BioFMWrapper

cfg = OmegaConf.load("configs/model/my_encoder.yaml")
# In a real run Hydra fills in ${data.*}; for a quick check, set the values by hand
cfg = OmegaConf.merge(OmegaConf.create({"data": {"num_channels": 8, "num_gestures": 6, "window_duration": 1.0},
                                        "experiment": {"name": "check"}}), cfg)
cfg = OmegaConf.create({"model": OmegaConf.to_container(cfg.model, resolve=True)})

fm = setup_model(cfg.model.fm, device="cpu")                    # naming + constructor
tokens = fm(torch.randn(2, 8, int(1.0 * cfg.model.sample_rate)))
print(tokens.shape)                                              # expect (B, C', N, D)

wrapper = BioFMWrapper(cfg.model.wrapper, fm)                    # head built from your output
print(wrapper(torch.randn(2, 8, 1000)).shape)                    # expect (B, n_outputs)
```

---

## 5. Running it

Check that Hydra composes your config:

```bash
python -m scripts.main +experiment=gesture_classification model=my_encoder dataset=epn612
```

To include your model in the benchmark sweep, add its config name to the `model:` line under `hydra.sweeper.params` in each `configs/experiment/*.yaml` you want to run (the existing line reads `model: neurorvq, tinymyo, physiowave`). The sweep covers all splits, datasets, strategies and seeds, and results are written to `experiments/<run>/`. Make sure your pretrained weights are present at the `fm.checkpoint` path, or only run the from-scratch setting (`task.from_scratch=True`).

---

## 6. Checklist for comparable results

- [ ] The model's forward pass returns embeddings only, with shape `(B, C', N, D)` (or `(B, N, D)`).
- [ ] The same model works for every dataset's channel count and the 1 s window (also at the other window sizes you intend to report).
- [ ] `load_checkpoint` loads the released weights, and you've checked the missing/unexpected keys.
- [ ] A from-scratch run exists next to every pretrained run, so you can separate pretraining from model capacity.
- [ ] The head, pooling (`mean`), training schedule and seeds (2, 50, 100) are unchanged from the benchmark settings.
- [ ] Any preprocessing differences from the paper's pipeline are stated.

---

## Supervised models (experimental)

Supervised baselines (no pretraining, no wrapper) use the `supervised_classification` task and a model config whose `model.name` matches the module. The constructor receives every key under `cfg.model` except `name` and `checkpoint`, or the whole config if it has an argument named `cfg`. `src/models/cnn.py` shows the layout, but supervised models are not yet part of the benchmark sweeps, and the path needs these workarounds:

- `cfg.model` also contains `sample_rate` and `wrapper` (added by the task config), so the constructor has to accept or ignore them, for example with `**kwargs`, or take `cfg`.
- The default experiment name references `model.fm.name` and `model.wrapper.pooling_type`, which a supervised config doesn't have. Override `experiment.name` in your config.
- No model config for the included `CNN` exists in `configs/model/`.

---

## Troubleshooting

| Error | Cause |
|---|---|
| `ImportError: Could not import module src.models.<name>` | No `<name>.py` or `<name>/__init__.py` in `src/models/`, or `fm.name` in the config doesn't match |
| `ImportError: Expected class '<name>' in 'src.models.<name>'` | Class name doesn't equal the module name without underscores (check spelling, no underscores in the class name, and that a package's `__init__.py` exports it) |
| `TypeError: __init__() got an unexpected keyword argument` | A key under `model.fm` isn't a constructor argument |
| `FileNotFoundError: Foundation model checkpoint not found` | `fm.checkpoint` path is wrong, or the weights aren't downloaded (`python -m scripts.download_checkpoints`). Not raised for from-scratch runs |
| `AttributeError: ... has no attribute 'pos_embed'` | `finetune_spacial_embedding: True` on a model without `pos_embed` |
| `ValueError: Unknown pooling type` | `pooling_type` isn't one of the listed names |
| Shape error inside `BioFMWrapper` | `forward` doesn't return `(B, C', N, D)` or `(B, N, D)`, or it doesn't accept the dataset's channels and window length |
| `InterpolationKeyError` while loading a config | A `${...}` key is missing, such as `data.num_channels` (comes from the dataset config) or `experiment.name` |