# Guide for the CNN and LSTM (Cameron)

> **Note:** this is the original handoff guide, written when every script sat in one folder.
> The repo now uses `data_pipeline/`, `shared/`, `training/` and `training/ablations/`, and the
> scripts are run as modules from the repo root (e.g. `python -m training.train_cnn`). Paths are
> found automatically from the repo location. The commands below are updated; see the main
> README for the full run order.

Cooper's side is done: data pipeline, LightGBM baseline, MLP and Transformer (built, tuned and
final-run). This guide shows how to plug the CNN and LSTM into the same code, so all five models
are trained, tuned and evaluated the same way, and one script compares them.

## 1. Setup

- Put everything in one folder, e.g. `~/ML_FinalProject/`, with the data in `~/ML_FinalProject/data/prepared/`.
  `evaluate.py` sets both paths near the top (`data_dir`, `results_dir`). Edit those two lines
  if your folders are somewhere else.
- Python packages: `numpy scikit-learn matplotlib torch`. (`thrember`/`polars` are only needed to rebuild the data.)
- The data is already scaled. See `prepared/README.md` for files, labels and feature columns.

## 2. Files you're getting

| File | What it's for |
|---|---|
| `prepared/` (+ `README.md`, `prepare_data.py`) | The shared dataset |
| `evaluate.py` | Shared metrics, JSON results and confusion-matrix plots (the evaluation pipeline; review or extend as you like) |
| `train_mlp.py` | Shared helpers: `get_device`, `load_split`, `predict`, `train_one_epoch` |
| `train_transformer.py` | **The template to copy** for `train_cnn.py` and `train_lstm.py` |
| `tune.py` | 12-trial random search + final 3-seed runs; already has the CNN and LSTM search ranges |
| `analyze_results.py` | Week-5 comparison tables and figures for all models |
| `results/` (Cooper's) | Baseline, MLP and Transformer results, so the analysis includes all five models |

## 3. What `train_cnn.py` / `train_lstm.py` must provide

The easiest way: **copy `train_transformer.py`**, then:
1. Replace the `FeatureGroupTransformer` class with your CNN / LSTM.
2. Update `build_model(config)` to create it from the config.
3. Update `default_config` (keep `batch_size`, `max_epochs`, `early_stopping_patience`).
4. Change the result name `transformer_seed...` to `cnn_seed...` / `lstm_seed...`.

Leave `train_model`, `overfit_check` and the main block as they are. `tune.py` calls:

```python
train_model(config, X_train, y_train, X_val, y_val, class_weights, device, seed)
    -> (model, history, best_epoch)   # history = list of {"epoch", "train_loss", "val_macro_f1"}
```

**Config key names `tune.py` will fill in** (use these names in `build_model`):

| Model | Searched keys | Ranges (from the proposal) |
|---|---|---|
| CNN | `filters`, `kernel_size` | 32 / 64 / 128 · 3 / 5 |
| LSTM | `hidden_size`, `num_layers` | 64 / 128 / 256 · 1–2 |
| Both | `learning_rate`, `dropout`, `weight_decay` | 1e-3 / 3e-4 / 1e-4 · 0.1–0.5 · 1e-5–1e-3 |

Fixed for every model: Adam, batch size 512, up to 30 epochs, early stopping on validation
macro-F1 with patience 5, class-weighted cross-entropy (all handled by the copied `train_model`).

**Model input notes:**
- CNN: the byte-entropy histogram is columns `263:519` → `.reshape(-1, 1, 16, 16)`. The dense
  branch takes the other columns (`torch.cat([x[:, :263], x[:, 519:]], dim=1)`).
- LSTM: the 12 feature groups and their column ranges are listed in `prepared/README.md` and in
  `feature_groups` in `train_transformer.py`. The groups have different sizes, so give each group its
  own linear layer to a common size (the Transformer's `group_to_token` code does exactly this),
  then feed them to the LSTM in your chosen order.

## 4. Commands, in order

```bash
python -m training.train_cnn --overfit          # must print PASS
python -m training.train_cnn                    # first run (validation only)
python -m shared.tune --model cnn               # week 3: 12 trials -> results/best_config_cnn.json
python -m shared.tune --model cnn --final       # week 4: seeds 1-3 with test -> results/final_summary_cnn.json
```
Same for `lstm`. **Don't use `--test` or look at test scores before the final runs.**

**Matched trials:** trial N uses the same learning rate, dropout and weight decay for all four models,
so the MLP / Transformer / CNN / LSTM trials can be compared pair by pair.

## 5. Ablations

Add a flag to your config with a default (e.g. `config.get("use_dense_branch", True)`), then make a tiny wrapper file:

```python
# training/ablations/train_cnn_nodense.py
from training import train_cnn

def train_model(config, *args, **kwargs):
    return train_cnn.train_model({**config, "use_dense_branch": False}, *args, **kwargs)
```

```bash
python -m shared.tune --model cnn_nodense --final --config-from cnn
```
This reuses the tuned CNN settings and saves `cnn_nodense_final_seed*` results, which the analysis
shows as their own row. The LSTM group-order ablation works the same way (e.g. a
`group_order` flag and a `training/ablations/train_lstm_reversed.py` wrapper).

## 6. Comparing everything

Put all result JSON files in one `results/` folder (yours and Cooper's), then run:
```bash
python -m shared.analyze_results
```
This writes `results/analysis/`: an overall table, per-family F1, validation→test change per family,
the most common confusion pairs, and three figures.

**Timing note:** training and inference times are only comparable on the same GPU. Either run the
final seeds on Cooper's RTX 5080, or list each model's hardware in the report.

## 7. Results to beat (test macro-F1, mean ± std over 3 seeds)

| Model | Val macro-F1 | Test macro-F1 |
|---|---|---|
| LightGBM | 0.958 | 0.962 |
| MLP | 0.937 ± 0.002 | 0.945 ± 0.001 |
| Transformer | 0.939 ± 0.002 | 0.942 ± 0.002 |
