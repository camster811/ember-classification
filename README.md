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

The scripts are kept flat in the repo root on purpose, because they import each other by
module name (for example `train_cnn.py` imports `train_mlp`). Don't move them into
subfolders.

| Area | Files |
|---|---|
| Data pipeline | `download_data.py`, `vectorize_data.py`, `save_metadata.py`, `check_data.py`, `family_counts.py`, `prepare_data.py` |
| Shared code | `evaluate.py` (metrics, JSON results, confusion plots), `tune.py` (random search + final seeds), `analyze_results.py` |
| Models | `train_lightgbm_baseline.py`, `train_mlp.py`, `train_cnn.py`, `train_lstm.py`, `train_transformer.py` |
| Ablations | `train_cnn_nodense.py`, `train_lstm_reversed.py`, `train_lstm_shuffled.py` |
| Docs | `docs/DATA.md` (prepared dataset: files, labels, splits, preprocessing, feature layout), `docs/CNN_LSTM_GUIDE.md`, `ML_Final_Project_Summary.md` |
| Results | `results/` (per-run JSON, confusion matrices, tuning CSVs, best configs), `results/analysis/` (report, tables, figures) |

Trained weights (`results/*.pt`) and all data are not committed.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
# RTX 50-series GPUs: install a CUDA 12.8+ torch build first
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The data folder is expected at `~/ML_FinalProject/data` (prepared arrays in
`~/ML_FinalProject/data/prepared`). Paths are hard-coded near the top of `evaluate.py`
(`data_dir`, `results_dir`) and of each data script. Edit those lines if your checkout lives
elsewhere.

> **Note:** `download_data.py`, `vectorize_data.py` and `save_metadata.py` currently point at
> `~/ML_FinalProject/ember-venv/data`, while `check_data.py`, `family_counts.py` and
> `prepare_data.py` read from `~/ML_FinalProject/data`. Make them agree before rebuilding the data.

## Run order

```bash
# 1. Data
python download_data.py
python vectorize_data.py
python save_metadata.py
python check_data.py
python family_counts.py
python prepare_data.py

# 2. Baseline
python train_lightgbm_baseline.py

# 3. Deep models: repeat for each of mlp, cnn, lstm, transformer
python train_<model>.py --overfit          # sanity check: can it overfit a small subset?
python train_<model>.py                    # one run with default settings
python tune.py --model <model>             # 12-trial random search on validation
python tune.py --model <model> --final     # 3 seeds of the best config, scored on test

# 4. Ablations (reuse the tuned configs)
python tune.py --model cnn_nodense   --final --config-from cnn
python tune.py --model lstm_reversed --final --config-from lstm
python tune.py --model lstm_shuffled --final --config-from lstm

# 5. Comparison tables and figures -> results/analysis/
python analyze_results.py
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
