# Prepared Data: EMBER2024 Win32 Malware Family Classification

CAP 5610 final project (Cooper & Cameron). This folder holds the shared,
ready-to-train dataset for all four models (MLP, CNN, LSTM, Transformer). Every model
should load these files as they are, so that all four use the same samples, split
and preprocessing.

**The data is already log-scaled and standardized. Do not preprocess it again.**

---

## Quick start

```python
import json
import numpy as np

data_dir = "prepared"

# mmap_mode="r" keeps the arrays on disk and loads rows only when used (saves RAM)
X_train = np.load(f"{data_dir}/X_train.npy", mmap_mode="r")
y_train = np.load(f"{data_dir}/y_train.npy")
X_val   = np.load(f"{data_dir}/X_val.npy", mmap_mode="r")
y_val   = np.load(f"{data_dir}/y_val.npy")
X_test  = np.load(f"{data_dir}/X_test.npy", mmap_mode="r")
y_test  = np.load(f"{data_dir}/y_test.npy")

class_weights = np.load(f"{data_dir}/class_weights.npy")
with open(f"{data_dir}/dataset_info.json") as info_file:
    family_names = json.load(info_file)["families"]   # index = label number

print(X_train.shape, y_train.shape)   # (473520, 2568) (473520,)
```

Class-weighted loss, if using PyTorch:

```python
import torch
loss_function = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights))
```

---

## Files

| File | Shape | Type | Contents |
|---|---|---|---|
| `X_train.npy` | (473,520, 2,568) | float32 | Training features (4.9 GB) |
| `y_train.npy` | (473,520,) | int64 | Training labels, 0–9 |
| `X_val.npy` | (83,562, 2,568) | float32 | Validation features (0.9 GB) |
| `y_val.npy` | (83,562,) | int64 | Validation labels |
| `X_test.npy` | (144,618, 2,568) | float32 | Test features (1.5 GB) |
| `y_test.npy` | (144,618,) | int64 | Test labels |
| `class_weights.npy` | (10,) | float32 | Per-class weights for the loss function |
| `scaler.npz` | `mean`, `std`, each (2,568,) | float32 | Training-set mean/std (only needed to transform new raw data) |
| `dataset_info.json` | — | JSON | Family order, per-split counts, date ranges, class weights |

---

## Task and labels

Predict which of **10 malware families** a Windows (Win32) malware sample belongs to.
Labels are integers 0–9, in this order (same as `dataset_info.json`):

| Label | Family | Train | Validation | Test | Class weight |
|---|---|---|---|---|---|
| 0 | berbew | 220,124 | 36,690 | 92,086 | 0.215 |
| 1 | cosmu | 38,098 | 22,688 | 9,562 | 1.243 |
| 2 | wacatac | 37,468 | 7,650 | 12,238 | 1.264 |
| 3 | upatre | 42,200 | 1,754 | 6,430 | 1.122 |
| 4 | glupteba | 38,056 | 1,758 | 3,412 | 1.244 |
| 5 | expiro | 33,360 | 2,076 | 7,966 | 1.419 |
| 6 | flystudio | 32,312 | 1,950 | 1,912 | 1.466 |
| 7 | virut | 8,100 | 6,872 | 4,264 | 5.846 |
| 8 | floxif | 12,636 | 1,050 | 5,508 | 3.747 |
| 9 | blackmoon | 11,166 | 1,074 | 1,240 | 4.241 |
| | **Total** | **473,520** | **83,562** | **144,618** | |

**How the 10 families were chosen:** the largest training families that also have at
least 1,000 test samples. Three large training families were skipped because they almost
disappear in the test period: sfone (44,216 train / 132 test), grandoreiro (40,728 / 226)
and sinowal (34,560 / 18). A family with only 18 test samples can't be scored fairly.

**Imbalance:** berbew is about 46% of training data and 64% of test data. Use the
class-weighted loss, and report **macro-F1** as the main metric (each family counts
equally). Accuracy mostly reflects berbew.

---

## Splits (temporal, not random)

| Split | Dates (UTC, first submission) | Use for |
|---|---|---|
| Train | Sep 24, 2023 → Aug 9, 2024 | Fitting model weights |
| Validation | Aug 9, 2024 → Sep 21, 2024 | Hyperparameter search and early stopping only |
| Test | Sep 22, 2024 → Dec 14, 2024 | Final reported scores only, never for tuning |

- Train and test come from EMBER2024's own split (first 52 weeks / last 12 weeks).
- Validation is the **most recent 15%** of the training period, sorted by first submission date.
- Splitting by time copies real use: a detector trained on past malware has to handle
  newer malware. A random split would mix future samples into training and inflate scores.
- The splits don't overlap in time.

**Drift is already visible:** cosmu goes from about 8% of training to about 27% of validation,
and virut nearly matches its training count in a much shorter window, while upatre,
glupteba and expiro shrink. Expect validation and test scores to differ from training
scores. Measuring that drop is part of the evaluation plan.

---

## Preprocessing (already applied)

1. **Missing / infinite values** → set to 0.
2. **Sign-preserving log scaling** on every feature: `sign(x) * log(1 + |x|)`.
   This compresses huge values (file sizes, counts) so they don't dominate.
3. **Standardization:** subtract the mean and divide by the standard deviation, per feature.
   Mean/std were computed **on the training split only** and then applied to validation
   and test, so nothing from the newer periods leaks into training. Constant
   columns use std = 1. The values are saved in `scaler.npz`.
4. **Class weights:** `n_train / (10 * count_per_class)` (the "balanced" formula), computed on
   the training split.

---

## Feature layout (2,568 columns)

Each sample is EMBER2024's pre-extracted feature vector (no live malware is involved). Column
groups, in order. These are the natural groups for CNN input, LSTM time steps and
Transformer tokens:

| Columns | Count | Feature group |
|---|---|---|
| 0–6 | 7 | General file info |
| 7–262 | 256 | Byte histogram |
| **263–518** | **256** | **Byte-entropy histogram (CNN: reshape to 16×16)** |
| 519–695 | 177 | Strings |
| 696–919 | 224 | Header info |
| 920–2201 | 1,282 | Section info |
| 2202–2330 | 129 | Imports |
| 2331–2404 | 74 | Exports |
| 2405–2438 | 34 | Data directories |
| 2439–2471 | 33 | Rich header |
| 2472–2479 | 8 | Authenticode signature |
| 2480–2567 | 88 | PE format warnings |

Example, the CNN input:

```python
byte_entropy = np.asarray(X_train[:512, 263:519]).reshape(-1, 1, 16, 16)  # (batch, channel, 16, 16)
```

---

## How this data was made (`data_pipeline/prepare_data.py`)

The full pipeline, in order:

1. **Download** Win32 train/test (plus the small challenge set, which the package requires) with
   the `thrember` package from github.com/FutureComputing4AI/EMBER2024.
2. **Vectorize** with `thrember.create_vectorized_features(data_dir, label_type="family")`.
   This produces 3.12M train rows and 720K test rows (all Win32), including benign files.
3. **Save metadata** (family name, first submission date, file type) to
   `train_metadata.parquet` / `test_metadata.parquet`, row-aligned with the vectorized files.
   This is needed because thrember doesn't save which integer means which family, and drops the dates.
4. **`data_pipeline/prepare_data.py`**:
   - memory-maps the vectorized `.dat` files (the full train matrix is about 30 GB; it's never loaded whole),
   - keeps only rows from the 10 families above,
   - sorts the training rows by date and takes the newest 15% as validation,
   - applies log scaling + standardization (fit on train only),
   - writes everything to `data/prepared/`.

To re-run it, put `X_train.dat`, `X_test.dat` and the two metadata parquet files in `data/` at the
repo root (the script finds it from its own location), then run `python -m data_pipeline.prepare_data`
from the repo root.
To change the family list, edit `selected_families` in the script.

**Setup notes:**
- Python 3.10+, with `numpy`, `polars` and `thrember` (install from the EMBER2024 repo with `pip install .`).
- Pin `signify==0.8.1`. Newer versions removed `SignedPEFile`, which thrember imports.
- Don't call `thrember.read_vectorized_features` on the full dataset. It loads about 30 GB into RAM.

---

## Rules for all models

- Use these files as they are: same split, same preprocessing, same class weights.
- Tune on **validation** only (12 random-search trials per model, early stopping on validation macro-F1).
- Touch **test** only for the final 3-seed runs.
- Report macro-F1 (main), accuracy, weighted-F1, per-class precision/recall/F1 and a confusion matrix.
