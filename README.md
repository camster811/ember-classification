# Deep Learning Models for Malware Family Classification

CAP 5610 final project. Cooper & Cameron.

## Goal

We classify Windows malware into **10 families** using the **EMBER2024 Win32** feature
vectors (2,568 features per sample). The families are berbew, cosmu, wacatac, upatre,
glupteba, expiro, flystudio, virut, floxif and blackmoon. A **LightGBM** baseline is compared with four deep models:
an **MLP**, a **1D CNN**, an **LSTM** and a **Transformer** over feature groups.

- **Temporal split:** train, validation and test come from consecutive time periods, so the
  test set measures performance on newer malware than the models were trained on.
- **Headline metric:** macro-F1 over the 10 families. The classes are highly imbalanced
  (berbew dominates), so we also report accuracy and weighted-F1.
- **Ablations:** a CNN without its dense branch, plus an LSTM trained on reversed and on
  shuffled feature order. They test what the CNN and LSTM architectures actually rely on.

## Repository layout

```
data_pipeline/          build the dataset from EMBER2024
  download_data.py  vectorize_data.py  save_metadata.py
  check_data.py  family_counts.py  prepare_data.py
shared/                 code used by every model
  evaluate.py           metrics, JSON results, confusion-matrix plots, data/results paths
  tune.py               12-trial random search + final 3-seed runs
  analyze_results.py    cross-model comparison -> results/analysis/
training/               one script per model
  train_lightgbm_baseline.py  train_mlp.py  train_cnn.py  train_lstm.py  train_transformer.py
  ablations/
    train_cnn_nodense.py  train_lstm_reversed.py  train_lstm_shuffled.py
docs/
  DATA.md               prepared dataset: files, labels, splits, preprocessing, feature layout
  CNN_LSTM_GUIDE.md     original handoff guide for adding the CNN and LSTM
  ML_Final_Project_Summary.md
results/                per-run JSON, confusion matrices, tuning CSVs, best configs
  analysis/             report, tables and figures
```

The folders are Python packages, so **run every script as a module from the repo root**
(`python -m training.train_cnn`, not `python training/train_cnn.py`). That's what lets them
import each other (e.g. `training.train_cnn` uses helpers from `training.train_mlp` and
`shared.evaluate`).

Trained weights (`results/*.pt`) and all data are not committed.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
# RTX 50-series GPUs: install a CUDA 12.8+ torch build first
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Paths are found from the repo's own location, so a clone works wherever it lives:

- `data/` at the repo root holds the raw EMBER files, `.dat` vectors and metadata parquet
  files (set in each `data_pipeline/` script).
- `data/prepared/` holds the training arrays, and `results/` the outputs (set in
  `shared/evaluate.py`: `data_dir`, `results_dir`).

`data/` is not in the repo (tens of GB). Build it with the data pipeline below.

## Run order

All commands run from the repo root.

```bash
# 1. Data
python -m data_pipeline.download_data
python -m data_pipeline.vectorize_data
python -m data_pipeline.save_metadata
python -m data_pipeline.check_data
python -m data_pipeline.family_counts
python -m data_pipeline.prepare_data

# 2. Baseline
python -m training.train_lightgbm_baseline

# 3. Deep models: repeat for each of mlp, cnn, lstm, transformer
python -m training.train_<model> --overfit        # sanity check: can it overfit a small subset?
python -m training.train_<model>                  # one run with default settings
python -m shared.tune --model <model>             # 12-trial random search on validation
python -m shared.tune --model <model> --final     # 3 seeds of the best config, scored on test

# 4. Ablations (reuse the tuned configs; tune.py finds them in training/ablations/)
python -m shared.tune --model cnn_nodense   --final --config-from cnn
python -m shared.tune --model lstm_reversed --final --config-from lstm
python -m shared.tune --model lstm_shuffled --final --config-from lstm

# 5. Comparison tables and figures -> results/analysis/
python -m shared.analyze_results
```

## Results

From `results/analysis/analysis_report.md`. Deep models show mean ± std over 3 final seeds;
LightGBM is a single run.

| Model | Runs | Val macro-F1 | Test macro-F1 | Test accuracy | Test weighted-F1 | Parameters | Train s (per run) | Inference ms/sample |
|---|---|---|---|---|---|---|---|---|
| LightGBM | 1 | 0.9580 | 0.9622 | 0.9866 | 0.9867 | — | 300 | 0.0053 |
| MLP | 3 | 0.9373 ± 0.0021 | 0.9450 ± 0.0011 | 0.9790 ± 0.0003 | 0.9791 ± 0.0003 | 4,740,106 | 28 | 0.0002 |
| CNN | 3 | 0.9406 ± 0.0017 | 0.9472 ± 0.0006 | 0.9801 ± 0.0003 | 0.9802 ± 0.0003 | 1,214,026 | 98 | 0.0034 |
| LSTM | 3 | 0.9406 ± 0.0016 | 0.9432 ± 0.0020 | 0.9789 ± 0.0010 | 0.9791 ± 0.0010 | 595,722 | 54 | 0.0014 |
| Transformer | 3 | 0.9385 ± 0.0022 | 0.9417 ± 0.0022 | 0.9784 ± 0.0008 | 0.9785 ± 0.0007 | 926,730 | 110 | 0.0010 |
| CNN (no dense) | 3 | 0.8731 ± 0.0029 | 0.8583 ± 0.0086 | 0.9515 ± 0.0037 | 0.9520 ± 0.0036 | 589,130 | 110 | 0.0033 |
| LSTM (reversed) | 3 | 0.9414 ± 0.0013 | 0.9458 ± 0.0028 | 0.9803 ± 0.0009 | 0.9805 ± 0.0009 | 595,722 | 62 | 0.0014 |
| LSTM (shuffled) | 3 | 0.9418 ± 0.0016 | 0.9458 ± 0.0026 | 0.9806 ± 0.0008 | 0.9807 ± 0.0007 | 595,722 | 76 | 0.0014 |

See `results/analysis/analysis_report.md` for per-family F1, validation-to-test drift and
the most common confusions.

## Known issue: duplicated samples

The raw EMBER files were loaded twice during vectorization, so **every sample appears exactly
twice** in the prepared data. The metrics are unaffected. Every confusion-matrix count is
simply doubled, and precision, recall, F1 and accuracy are ratios. Sample counts reported by
the scripts (e.g. `dataset_info.json`) should be halved, though:

| Split | Unique samples |
|---|---|
| Train | 236,760 |
| Validation | 41,781 |
| Test | 72,309 |

## Team and roles

- **Cooper:** data pipeline, MLP, Transformer
- **Cameron:** CNN, LSTM, evaluation
