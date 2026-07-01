# Waterbird ILC for OOD Generalization

A PyTorch reproduction of the **Intermediate Layer Classifier (ILC)** framework from the
ICLR 2025 paper *"Intermediate Layer Classifiers for OOD Generalization"*, evaluated on the
**Waterbirds** dataset under the **zero-shot** setting.

> **One-line summary.** Instead of training a classifier on top of a neural network's
> *final* (penultimate) features, ILC trains a simple linear probe on **earlier-layer**
> features — and on subpopulation-shifted data like Waterbirds, an earlier layer
> (the *pen-penultimate*, here `layer4`) can be **more robust** than the last layer
> (`avgpool`), measured by **Worst-Group Accuracy (WGA)**.

---

## Table of contents

1. [What this repo contains](#what-this-repo-contains)
2. [Background: ILC in 30 seconds](#background-ilc-in-30-seconds)
3. [The Waterbirds task](#the-waterbirds-task)
4. [What the notebook does](#what-the-notebook-does)
5. [Setup](#setup)
6. [How to run](#how-to-run)
7. [How to read the results](#how-to-read-the-results)
8. [Configuration knobs](#configuration-knobs)
9. [Citation](#citation)

---

## What this repo contains

```
.
├── zero-shot.ipynb   # the entire pipeline (training, probing, evaluation, plots)
└── README.md         # this file
```

The Waterbirds **dataset is not included** (it is ~1 GB of images and has its own license).
See [Setup](#setup) for where to get it and where to put it.

---

## Background: ILC in 30 seconds

A neural network trained end-to-end on a spurious-correlated dataset learns to *entangle*
the spurious feature (here: the background) with the target (bird vs. waterbird). The
deeper you go, the more entangled the representation becomes — so the *final* penultimate
features, which a standard classifier head sits on top of, are the most spurious-correlated
ones.

The ILC observation: **earlier layers** can be more invariant to the spurious feature. A
simple linear probe trained on an *intermediate* layer's features can therefore generalize
better to the OOD test distribution (where the bird/background correlation is broken).

The paper reports that on Waterbirds, zero-shot, the **pen-penultimate** layer (Layer 7,
i.e. `layer4` in ResNet-50) reaches **86.7% WGA**, vs. only **79.4% WGA** for the
**penultimate** layer (Layer 8, i.e. `avgpool`) — a **+7.3 percentage-point** gap in favor
of the earlier layer.

---

## The Waterbirds task

A binary classification problem with a spurious background correlation:

| group | label `y`         | background `place` | meaning             | train count |
|------:|-------------------|--------------------|---------------------|------------:|
| 0     | landbird (`y=0`)  | land   (`place=0`) | aligned (majority)  | 3498        |
| 1     | landbird (`y=0`)  | water  (`place=1`) | conflicting (minor) | 184         |
| 2     | waterbird (`y=1`) | land   (`place=0`) | conflicting (minor) | 56          |
| 3     | waterbird (`y=1`) | water  (`place=1`) | aligned (majority)  | 1057        |

`group = 2 * y + place`.

The training split is heavily spurious-correlated (birds usually appear on their "expected"
background). The validation and test splits are **balanced across groups**, so a model that
relied on the spurious correlation will fail badly on the minority groups. **Worst-Group
Accuracy (WGA)** — the minimum accuracy across the four groups — is the headline metric.

---

## What the notebook does

The notebook has two parts.

### Part 0.5 — Train an ERM backbone on Waterbirds

The paper's "zero-shot" scenario means the **linear probe** sees only in-distribution (ID)
data. It does **not** mean the backbone is a bare ImageNet network — the backbone is first
trained end-to-end on the task. So the notebook:

1. Initializes a ResNet-50 from ImageNet weights.
2. Replaces its `fc` head with a 2-way classifier and trains **all parameters** with plain
   cross-entropy (ERM, group-blind) on the biased Waterbirds train split.
3. Each epoch, evaluates validation overall accuracy **and validation WGA**; keeps the
   checkpoint with the **best validation WGA** across epochs (model selection only — the
   training loss itself never sees group labels, matching the paper's Appendix A.9).
4. Caches the trained backbone to `erm_resnet50_waterbirds.pt` (skips retraining if the
   file already exists).
5. Reports the model's own test accuracy/WGA — this is the **"Base"** reference number.

### Part 1 — 17-block GAP sweep (fine-grained view)

- Freezes the ERM backbone, attaches forward hooks to every ResNet-50 bottleneck block
  (`layer1.0` … `layer4.2`) plus the final `avgpool`, and extracts **Global-Average-Pooled**
  features for each.
- Trains a zero-shot linear probe (Adam, cross-entropy, no group labels, no reweighting)
  on each layer's features and reports test WGA.
- Picks the best layer by validation WGA and compares against the penultimate (`avgpool`)
  baseline; plots WGA / mean-group / overall accuracy per layer.

### Part 2 — Paper-faithful 8-layer comparison (the decisive test)

This is the section that actually tests the paper's claim, using the paper's *own*
conventions rather than GAP pooling:

- **8 hook points exactly per the paper's Appendix A.1:**
  `["conv1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool"]`
  - `layer4` = **Layer 7 (pen-penultimate)**
  - `avgpool` = **Layer 8 (penultimate)**
- **Raw, unpooled features** (paper's Appendix C.3): for layers 1–7 the raw activation map
  is flattened and **PCA-reduced to 512 dimensions**. The PCA basis is fit on a small
  random training subset, and every image is projected through that fixed basis one batch
  at a time — the full raw feature matrix is never materialized in memory. Layer 8
  (`avgpool`) is already a compact 2048-d feature, so it is used unreduced.
- **Probe hyperparameter grid** (paper's Appendix A.2.2): learning rate
  `{1e-4, 1e-3, 1e-2}` × L1 penalty `{0, 1e-3, 1e-2}`, full-batch Adam, 100 epochs each,
  best combo per layer selected by validation WGA. (9 combos × 8 layers on ≤512-d features
  runs in well under a minute on GPU.)
- **Verdict cell** prints, side by side:
  - `Base` (the ERM model's own trained head)
  - `Last layer` (Layer 8 / `avgpool` probe — the standard "retrain the last layer" baseline)
  - `Layer 7` (pen-penultimate / `layer4` probe — the ILC candidate)
  - `Best layer` (picked by validation WGA)
  - the **`Layer 7 - Layer 8`** gap and a `CONFIRMS` / `DOES NOT CONFIRM` verdict
  - the paper's reported 86.7% vs 79.4% for reference
- A plot of test WGA vs. layer index (1–8), highlighting Layer 7 and Layer 8.

---

## Setup

### 1. Clone

```bash
git clone https://github.com/sakib00799/Waterbird_ILC_FOR_OOD_GENERALIZATION.git
cd Waterbird_ILC_FOR_OOD_GENERALIZATION
```

### 2. Install Python dependencies

Tested with Python 3.10+ and:

```bash
pip install torch torchvision numpy pandas pillow matplotlib jupyter
```

A CUDA GPU is strongly recommended — ERM training of the ResNet-50 backbone takes ~15–20
minutes on a modest GPU (and is cached afterward), but would be very slow on CPU.

### 3. Download the Waterbirds dataset

This notebook expects the standard Waterbirds release (the same one used by the original
WILDS / GroupDRO papers). It consists of:

- a `metadata.csv` file with columns `img_filename, y, place, split`, and
- the per-class image folders `001.Black_footed_Albatross/`, `002.Laysan_Albatross/`, …,
  `200.Common_Yellowthroat/` (the CUB-200 bird images that Waterbirds is built from).

Place **both** `metadata.csv` and the class folders **in the same directory as the
notebook** (i.e. the repo root after cloning). The directory layout should look like:

```
.
├── zero-shot.ipynb
├── README.md
├── metadata.csv
├── 001.Black_footed_Albatross/
├── 002.Laysan_Albatross/
├── ...
└── 200.Common_Yellowthroat/
```

If you prefer to keep the dataset elsewhere, edit `DATA_ROOT` in the first code cell of the
notebook (or just point `find_data_root()` at your dataset location).

> The dataset is not redistributed in this repo due to licensing — please obtain it
> through the official Waterbirds / WILDS release.

---

## How to run

Open the notebook and run all cells top to bottom:

```bash
jupyter notebook zero-shot.ipynb
```

Or, headlessly:

```bash
jupyter nbconvert --to notebook --execute zero-shot.ipynb --output zero-shot.ipynb
```

**First run timeline** (on a typical GPU):

| step                              | time             | cached afterward? |
|-----------------------------------|------------------|-------------------|
| ERM backbone training             | ~15–20 min       | yes (`*.pt`)      |
| Part-1 17-block GAP extraction    | ~2–3 min         | yes (`ilc_cache_erm17/`) |
| Part-2 8-layer PCA extraction     | ~15–20 min       | yes (`ilc_cache_erm8pca/`) |
| Probe grid search (Part 2)        | < 1 min          | no (very cheap)   |

Re-running the notebook will skip all expensive steps and just reload from disk, then
re-run the (cheap) probe training and re-print the verdict.

---

## How to read the results

- **WGA (Worst-Group Accuracy)** is the only metric that matters for the paper's claim.
  Overall accuracy is dominated by the two majority groups and hides the
  spurious-correlation failure.
- **Part 1** is a fine-grained view; with naive GAP pooling it typically does **not** show
  the paper's effect — that's expected. It's there for context.
- **Part 2** is the decisive test. Look at the verdict cell's `Layer 7 - Layer 8` line:
  - `> 0` → **CONFIRMS** the paper's claim (pen-penultimate beats penultimate).
  - `<= 0` → **DOES NOT CONFIRM** in this run.

If Part 2 doesn't confirm, in order of likely impact:

1. **ERM backbone spurious fit.** Check the `val_WGA` trace printed during ERM training
   above. If it collapsed very low, the backbone over-fit the spurious correlation; try
   `train_erm_backbone(force=True)` with different `ERM_EPOCHS` / `ERM_LR`.
2. **PCA subset too small.** Increase `PCA_FIT_SUBSET` (must stay above `PCA_DIM = 512`,
   since a PCA basis fit from N samples has rank at most N).
3. **Probe grid too narrow.** Widen `GRID_LRS` / `GRID_L1`.

Because ERM training is stochastic, results vary run-to-run with the seed — for a robust
comparison, repeat the whole notebook across a few seeds and compare mean ± std.

---

## Configuration knobs

All configurable values live in the early code cells of the notebook:

| knob             | what it controls                                  |
|------------------|---------------------------------------------------|
| `SEED`           | reproducibility seed                              |
| `ERM_EPOCHS`     | number of ERM backbone training epochs            |
| `ERM_LR`, `ERM_WD`, `ERM_MOMENTUM`, `ERM_BATCH_SIZE` | ERM optimizer settings |
| `IMG_SIZE`, `BATCH_SIZE`, `NUM_WORKERS` | data loading                   |
| `PROBE_EPOCHS`, `PROBE_LR`, `PROBE_WD`  | Part-1 probe optimization       |
| `PAPER_LAYERS`   | the 8-layer definition (paper Appendix A.1)       |
| `PCA_DIM`, `PCA_FIT_SUBSET` | Part-2 PCA reduction                  |
| `GRID_LRS`, `GRID_L1`, `GRID_EPOCHS` | Part-2 probe hyperparameter grid |

To force-retrain the ERM backbone: `train_erm_backbone(force=True)` (or delete
`erm_resnet50_waterbirds.pt`).

To force-re-extract cached features: delete the relevant `ilc_cache_*/` folder (or pass
`force=True` to the extraction functions).

---

## Citation

If you use this work, please cite the original paper:

```bibtex
@inproceedings{intermediatelayer2025,
  title     = {Intermediate Layer Classifiers for OOD Generalization},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025}
}
```

And the Waterbirds / WILDS benchmark it relies on:

```bibtex
@inproceedings{wilds2021,
  title     = {WILDS: A Benchmark of in-the-Wild Distribution Shifts},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2021}
}
```
