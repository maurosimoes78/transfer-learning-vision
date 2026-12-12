# transfer-learning-vision

[![CI](https://github.com/maurosimoes78/transfer-learning-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/maurosimoes78/transfer-learning-vision/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

How much of an ImageNet-pretrained network do you actually need to retrain to classify a
small dataset well? This project answers that question with measurements instead of rules
of thumb. It takes two common backbones — **ResNet-18** and **MobileNetV3-Large** — and adapts
them to the 37 cat and dog breeds of **Oxford-IIIT Pet** with three freezing strategies:

| Strategy | What is trained |
|---|---|
| **Linear probe** | only the new classification layer; the backbone is a frozen feature extractor |
| **Partial** | the new layer plus the last backbone stage (`layer4` on ResNet, the pre-logits MLP on MobileNetV3) |
| **Full fine-tuning** | every layer, with a 10× smaller learning rate on the pretrained weights |

For every run it records trainable parameters, wall-clock and GPU compute time, peak GPU
memory, learning curves, and top-1/top-5 accuracy on the official test split.

**TL;DR:** a frozen backbone already reaches 88.7–91.3% top-1; unfreezing only the last stage
was the most accurate option on both backbones (up to 91.4%), and full fine-tuning cost 2–4× more
GPU compute per epoch without improving accuracy on this 3.3k-image training set.

## Results

All numbers below come from a single run of `tlvision compare --epochs 8 --batch-size 64`
(seed 42) and are copied verbatim from [`docs/results.md`](docs/results.md), which the command
generates.

**Setup.** Oxford-IIIT Pet, 37 classes: 3,311 training and 369 validation images (a seeded,
per-class 90/10 split of the official `trainval` set) and the 3,669-image official `test` set,
used only once per run. 224×224 inputs, `basic` augmentation (random resized crop, horizontal
flip, colour jitter), AdamW with a one-cycle schedule (head learning rate 1e-3, pretrained layers
1e-4), label smoothing 0.1, fp16 mixed precision, 8 epochs, best-validation checkpoint.
Hardware: one NVIDIA GeForce RTX 5060 Ti (16 GB), PyTorch 2.14 with CUDA 13, four data-loading
workers. The GPU was shared with other workloads while these runs were made.

| Backbone | Strategy | Trainable params | % of total | Wall time (s) | GPU compute / epoch (s) | Peak GPU mem (MB) | Best val acc | Test top-1 | Test top-5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | linear probe | 18,981 | 0.2% | 80 | 1.13 | 257 | 93.8% | 88.7% | 99.4% |
| ResNet-18 | partial (last stage) | 8,412,709 | 75.1% | 78 | 1.04 | 257 | 94.0% | **90.5%** | 99.1% |
| ResNet-18 | full fine-tuning | 11,195,493 | 100.0% | 82 | 2.41 | 762 | 94.0% | 88.2% | 99.0% |
| MobileNetV3-Large | linear probe | 47,397 | 1.1% | 82 | 0.76 | 282 | 94.9% | 91.3% | 99.8% |
| MobileNetV3-Large | partial (last stage) | 1,277,477 | 30.1% | 105 | 0.89 | 282 | 94.9% | **91.4%** | 99.8% |
| MobileNetV3-Large | full fine-tuning | 4,249,429 | 100.0% | 154 | 3.89 | 1,402 | 93.2% | 90.7% | 99.3% |

*Wall time* is the whole training phase (8 epochs, including validation and data loading).
*GPU compute / epoch* is the time spent in forward, backward and optimiser steps only, measured
with CUDA events, as the median of epochs 2–8 (epoch 1 is dominated by cuDNN autotuning).
*Peak GPU mem* is the extra memory allocated during an epoch, same median.

![Validation accuracy per epoch](docs/figures/val_accuracy.png)

![Training loss per epoch](docs/figures/train_loss.png)

![Test accuracy against GPU compute per epoch](docs/figures/accuracy_vs_time.png)

### What the numbers say

- **A frozen backbone is already a strong baseline.** Training 0.2–1.1% of the weights reaches
  88.7% (ResNet-18) and 91.3% (MobileNetV3-Large) top-1 on the test set, with top-5 above 99%.
  ImageNet features transfer almost directly to pet breeds.
- **Full fine-tuning did not pay off here.** On both backbones it was not more accurate than the
  partial strategy (88.2% vs 90.5% on ResNet-18, 90.7% vs 91.4% on MobileNetV3), while costing
  2.3–4.4× more GPU compute per epoch and 3–5× more activation memory. With ~3,300 training
  images it fits the training set almost perfectly (99.5% training accuracy) without a matching
  gain on validation: classic overfitting of a small dataset.
- **Unfreezing only the last stage is the sweet spot.** It gave the best test accuracy for both
  backbones at roughly the compute cost of a linear probe, because gradients stop at the first
  trainable stage and the early, high-resolution layers never run a backward pass.
- **MobileNetV3-Large is the better choice for this task:** higher accuracy than ResNet-18 with
  2.6× fewer parameters, under every strategy.
- **Wall-clock time barely differs (78–154 s)** because JPEG decoding and augmentation on four CPU
  workers, not the GPU, are the bottleneck at this model size. That is why the table reports GPU
  compute separately; it is the cost that grows with the number of trainable layers.

**Caveats.** These are single-seed results. Runs use cuDNN autotuning (not `--deterministic`),
and an earlier, otherwise identical run of ResNet-18 full fine-tuning scored 90.3% instead of
88.2%, so differences of about two points between strategies on the same backbone are within
run-to-run noise. The robust conclusions are the cost differences and the fact that full
fine-tuning brings no clear accuracy gain on a dataset of this size; a longer schedule or a
lower learning rate could change the ranking of the full fine-tuning runs.

## Design

The code is a small library (`src/tlvision`) with a CLI on top. Each variation point is a
named design pattern, so adding a backbone, a strategy or a dataset is a new class in one
file and a registration line — nothing else changes.

| Module | Responsibility | Pattern |
|---|---|---|
| `backbones.py` | build a torchvision model, swap its head, describe it as *stages + head* (`TransferModel`) | **Factory Method** + Registry |
| `freezing.py` | which parameters train, their learning rates, frozen BatchNorm kept in eval mode | **Strategy** (`LinearProbe`, `PartialFineTune`, `FullFineTune`) |
| `training.py` | the epoch loop: optimiser → train → validate → schedule → notify → keep best | **Template Method** (`Trainer.fit`) + **Observer** (`EpochObserver`) |
| `data.py` | where the images come from (Oxford-IIIT Pet or synthetic) | **Strategy** (`DatasetSource`) |
| `transforms.py` | eval pipeline and `none` / `basic` / `strong` augmentations | Registry |
| `experiment.py` | wires everything together for one run, checkpoints, prediction | **Composition root** |
| `reporting.py` | Markdown table and charts from the runs' `metrics.json` | — |

Freezing strategies only see the `TransferModel` abstraction (an ordered list of stages and a
head), never architecture-specific attributes, so they work unchanged on any registered
backbone. A detail that is easy to get wrong: setting `requires_grad=False` does **not** stop
BatchNorm from updating its running statistics in `train()` mode. `FreezeStrategy.set_train_mode`
keeps every fully frozen normalisation layer in eval mode, and a test checks that its running
mean does not move.

Training uses AdamW with a one-cycle schedule, label smoothing 0.1, mixed precision on CUDA,
and restores the weights of the best validation epoch before testing.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
# Pick the PyTorch build for your platform first (https://pytorch.org/get-started/locally/),
# e.g. CPU only:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

The dataset (≈790 MB, the official `trainval` and `test` splits) is downloaded on first use
from the Parquet export on the Hugging Face Hub and unpacked to JPEG files under `--data-root`.

### Train one configuration

```bash
tlvision train --backbone resnet18 --strategy linear_probe --epochs 8
tlvision train --backbone mobilenet_v3_large --strategy partial --partial-stages 2
```

Every `RunConfig` field is a flag (`tlvision train --help`): batch size, learning rate,
backbone learning-rate scale, augmentation (`none`, `basic`, `strong`), image size, seed,
`--deterministic`, `--no-mixed-precision`, device and more. Each run writes
`runs/<backbone>-<strategy>/metrics.json` and `model.pt`.

### Reproduce the comparison

```bash
tlvision compare --epochs 8 --batch-size 64 --report-dir docs
```

This trains every backbone × strategy pair, then writes `docs/results.md` and the charts in
`docs/figures/`.
`--skip-existing` resumes an interrupted comparison; `tlvision report` rebuilds the table and
charts from existing runs.

### Evaluate and predict

```bash
tlvision evaluate runs/resnet18-partial/model.pt
tlvision predict runs/resnet18-partial/model.pt my_cat.jpg my_dog.jpg --top-k 3
```

`predict` prints JSON with the top-k breeds and their probabilities for each image.

## Reproducibility

`seed_everything` seeds Python, NumPy and PyTorch, and the data loaders get a seeded generator
and a `worker_init_fn`; the train/validation split is a seeded per-class split. With
`--deterministic`, cuDNN is forced into deterministic kernels, and the test suite asserts
that two runs with the same seed produce identical loss histories. The published numbers were
produced without `--deterministic` (cuDNN autotuning on), so re-running them gives results that
agree closely but not bit for bit.

## Tests

```bash
pytest          # 40+ tests, CPU only, no download (backbones built with random weights)
ruff check src tests
```

The suite covers:

- **freezing** — exactly the expected parameters are trainable for each strategy, trainable
  counts are strictly ordered, frozen weights are unchanged after an optimiser step, frozen
  BatchNorm stays in eval mode with fixed running statistics, parameter groups and learning rates;
- **shapes** — output shape per backbone, head sized to the dataset, stages + head cover every
  parameter;
- **transforms** — output size for every augmentation, ImageNet normalisation, deterministic
  eval pipeline, seeded augmentation;
- **data** — the stratified split is disjoint, complete, balanced and seed-dependent;
- **end to end** — training on synthetic data writes metrics and a checkpoint, the same seed
  reproduces the same history, and the `train` → `predict` → `evaluate` → `report` CLI path works.

CI runs lint and tests on Python 3.10 and 3.12 with CPU-only PyTorch.

## Project layout

```
src/tlvision/   library and CLI
tests/          pytest suite
docs/           results table and charts of the published runs
```

## License

MIT — see [LICENSE](LICENSE). Oxford-IIIT Pet is distributed by its authors under
CC BY-SA 4.0 (O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, *Cats and Dogs*, CVPR 2012).
