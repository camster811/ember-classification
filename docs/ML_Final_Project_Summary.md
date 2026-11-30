# CAP 5610 Final Project — Summary

**Title:** Deep Learning Models for Malware Family Classification
**Course:** CAP 5610 Machine Learning, UCF, Fall 2026 (default course project)
**Team (2):** Cooper and Cameron

## Status (Nov 30, 2026)
- **All experiments are done:** LightGBM baseline; MLP, CNN, LSTM, Transformer (each a 12-trial search + 3-seed final runs); 3 ablations (CNN without dense branch, LSTM reversed, LSTM shuffled); week-5 analysis over all of them. All runs on Cooper's RTX 5080 (LightGBM on CPU).
- **⚠ Duplicated data discovered (Nov 29):** every sample appears exactly twice (raw files were loaded twice during vectorization). **Decision: keep the results, report corrected counts and explain the duplication** (no time to rebuild). See "Data duplication" below.
- Next: final presentation deck (.pptx), then the final report.

## Goal
Given a malware sample's features, predict which of **10 malware families** it belongs to. Build four deep learning models (MLP, CNN, LSTM, Transformer) and compare them on the same data, split and metrics, against a LightGBM baseline.

**Why it matters:** antivirus tools can flag a file as malicious, but knowing the *family* tells defenders what it does (steals passwords, encrypts files, spies) and how to respond. Family classification is used instead of malicious/benign detection because the course requires more than 2 classes.

## Roles (from the proposal)
| Person | Models | Shared responsibility |
|---|---|---|
| Cooper | MLP, Transformer | Shared data pipeline |
| Cameron | CNN, LSTM | Evaluation pipeline |

## Dataset: EMBER2024
- Public malware benchmark: 3.2M malicious and benign files from VirusTotal, Sep 2023 – Dec 2024; 6 file types (Win32, Win64, .NET, APK, ELF, PDF).
- Each sample is a pre-extracted feature vector (headers, imports, byte patterns, strings) — no live malware handled. Labels: malicious/benign, family, behavior tags.
- **Subset used:** malicious Win32 files from 10 families. Meets course minimums (>100K train, >10K test, >20 attributes) with the corrected counts.
- Hugging Face: joyce8/EMBER2024; code: github.com/FutureComputing4AI/EMBER2024

## Data duplication (found Nov 29)
- Metadata check: Win32 train 3,120,000 rows but **1,560,000 unique sha256**; test 720,000 rows, **359,994 unique sha256** → every file was loaded exactly twice (likely two copies of the raw `.jsonl` files in the folder during vectorization). Within the prepared splits, distinct feature vectors are exactly half of each split (one extra genuinely identical pair in train). All per-family counts were even.
- **Effect on results:** evaluation metrics are unchanged — when every test sample is doubled, all confusion-matrix counts double, and precision/recall/F1/accuracy are ratios. Class weights are unchanged (ratios). Training: each "epoch" was effectively two passes over the data, so epoch counts and training times are inflated ~2× relative to clean data.
- **Effect on reporting:** every sample count must be halved (table below). The family-selection threshold of "≥1,000 test samples" was applied to doubled counts, so the real rule was **≥500 test samples**.
- Report wording: state the duplication, the check that found it, why metrics are unaffected, and that counts below are corrected.

**Corrected split** (no date overlap between splits):

| Split | Dates (UTC) | Samples (corrected) | Rows as stored (2×) |
|---|---|---|---|
| Train | 2023-09-24 → 2024-08-09 | 236,760 | 473,520 |
| Validation | 2024-08-09 → 2024-09-21 | 41,781 | 83,562 |
| Test | 2024-09-22 → 2024-12-14 | 72,309 | 144,618 |

| Label | Family | Train | Val | Test | Class weight |
|---|---|---|---|---|---|
| 0 | berbew | 110,062 | 18,345 | 46,043 | 0.215 |
| 1 | cosmu | 19,049 | 11,344 | 4,781 | 1.243 |
| 2 | wacatac | 18,734 | 3,825 | 6,119 | 1.264 |
| 3 | upatre | 21,100 | 877 | 3,215 | 1.122 |
| 4 | glupteba | 19,028 | 879 | 1,706 | 1.244 |
| 5 | expiro | 16,680 | 1,038 | 3,983 | 1.419 |
| 6 | flystudio | 16,156 | 975 | 956 | 1.466 |
| 7 | virut | 4,050 | 3,436 | 2,132 | 5.846 |
| 8 | floxif | 6,318 | 525 | 2,754 | 3.747 |
| 9 | blackmoon | 5,583 | 537 | 620 | 4.241 |

- **Family selection rule:** the largest training families with at least 500 (real) test samples. Skipped despite large training counts because they nearly vanish in the test period (concept drift): sfone (22,108 train / 66 test), grandoreiro (20,364 / 113), sinowal (17,280 / 9). Caveat: the rule looks at test-period counts, which favors families that persist over time and likely makes the test set easier (every model scores higher on test than on validation).
- berbew is ~46% of train and ~64% of test → macro-F1 is the headline metric.
- Drift inside the training period: cosmu and virut surge in the validation window (cosmu ~8% of train vs ~27% of validation), while upatre, glupteba and expiro shrink.

## Data pipeline notes
- `thrember` vectorization with family labels; metadata saved to parquet (row order matches the `.dat` files). Pin `signify==0.8.1`. Never call `read_vectorized_features` on the full set; memory-map the `.dat` files.
- `data_pipeline/prepare_data.py`: selects the 10 families, newest 15% (by `first_submission_date`) as validation, sign-preserving log scaling + standardization fit on train only; saves `X/y_{train,val,test}.npy`, `scaler.npz`, `class_weights.npy`, `dataset_info.json` to `data/prepared/`.

## Code
| File | Purpose |
|---|---|
| `data_pipeline/` | Download, vectorize, metadata, checks, `prepare_data.py` (build the prepared split) |
| `shared/evaluate.py` | Shared metrics → `results/<model>_<split>.json` + confusion-matrix PNG |
| `training/train_lightgbm_baseline.py` | EMBER's family LightGBM config + class weights (CPU) |
| `training/train_mlp.py` | MLP + shared helpers (`get_device`, `load_split`, `predict`, `train_one_epoch`) |
| `training/train_transformer.py` | Transformer (defines `feature_groups`) |
| `training/train_cnn.py` / `train_lstm.py` | CNN (`use_dense_branch` flag) / LSTM (`group_order` flag) |
| `training/ablations/` (`train_cnn_nodense.py`, `train_lstm_reversed.py`, `train_lstm_shuffled.py`) | Ablation wrappers |
| `shared/tune.py` | 12-trial search per model (resumable) and `--final` 3-seed runs; ablations via `--final --config-from <base>` |
| `shared/analyze_results.py` | Cross-model analysis → `results/analysis/` (report .md, CSVs, 3 figures) |
| `docs/CNN_LSTM_GUIDE.md` | Handoff guide for Cameron |

Fixed for every model: Adam, batch 512, up to 30 epochs, early stopping on val macro-F1 (patience 5), class-weighted cross-entropy, model seed 0 in the search. Trial N uses the same learning rate, dropout and weight decay for all four models (matched comparison).

## Final results (test set; deep models = mean ± std over seeds 1–3)

| Model | Val macro-F1 | **Test macro-F1** | Test accuracy | Params | Train s/run | Inference ms/sample |
|---|---|---|---|---|---|---|
| LightGBM | 0.958 | **0.962** | 0.987 | — | 300 (CPU) | 0.0053 (CPU) |
| CNN | 0.941 ± 0.002 | **0.947 ± 0.001** | 0.980 | 1,214,026 | 98 | 0.0034 |
| MLP | 0.937 ± 0.002 | 0.945 ± 0.001 | 0.979 | 4,740,106 | 28 | 0.0002 |
| LSTM | 0.941 ± 0.002 | 0.943 ± 0.002 | 0.979 | 595,722 | 54 | 0.0014 |
| Transformer | 0.939 ± 0.002 | 0.942 ± 0.002 | 0.978 | 926,730 | 110 | 0.0010 |

Training times are on duplicated data (≈2 passes per epoch); deep-model times are on the same GPU, so they compare fairly with each other but not with LightGBM's CPU time.

**Best hyperparameters** (`results/best_config_<model>.json`):

| Setting | MLP (trial 3) | Transformer (trial 4) | CNN (trial 7) | LSTM (trial 11) |
|---|---|---|---|---|
| Learning rate | 1e-4 | 3e-4 | 3e-4 | 1e-3 |
| Dropout | 0.44 | 0.2 | 0.5 | 0.26 |
| Weight decay | 3.6e-4 | 1.7e-4 | 1.1e-4 | 1.5e-4 |
| Architecture | 3 × 1,024 units | token 128, 2 heads, 3 layers | 64 filters, 5×5 kernel | hidden 128, 2 layers |
| Search val macro-F1 | 0.9389 | 0.9412 | 0.9433 | 0.9433 |

**Search (12 matched trials each, val macro-F1):** MLP 0.928–0.939 (mean 0.934); Transformer 0.932–0.941 (0.936); CNN 0.931–0.943 (0.936); LSTM 0.931–0.943 (**0.939**). LSTM had the best score in 8 of 12 matched trials, CNN 3, Transformer 1, MLP 0. By learning rate: 1e-3 is worst for MLP/Transformer/CNN, but the LSTM is barely affected; 1e-4 is best for MLP and CNN but worst for the LSTM.

**Ablations (test macro-F1):**
- **CNN without dense branch: 0.858 ± 0.009** (−8.9 points vs full CNN). The entropy grid alone still carries real signal, but the dense branch is essential. It is the only model whose macro-F1 drops from validation to test (−0.015), with the largest family drops (virut −0.116, blackmoon −0.111), and it dumps confused samples into wacatac (blackmoon→wacatac 27%, flystudio→wacatac 22%, virut→wacatac 21%).
- **LSTM group order:** default 0.943 ± 0.002, reversed 0.946 ± 0.003, shuffled 0.946 ± 0.003 — differences are within seed noise (the proposal's order is, if anything, slightly worst) → **order doesn't matter**, confirming that EMBER features have no natural sequence.

Per-family **test** F1:

| Family | LightGBM | MLP | CNN | LSTM | Transformer | CNN no dense |
|---|---|---|---|---|---|---|
| berbew | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.996 |
| cosmu | 0.990 | 0.984 | 0.984 | 0.985 | 0.983 | 0.975 |
| wacatac | 0.936 | 0.900 | 0.905 | 0.901 | 0.892 | 0.772 |
| upatre | 0.990 | 0.986 | 0.988 | 0.983 | 0.986 | 0.974 |
| glupteba | 0.968 | 0.967 | 0.966 | 0.965 | 0.968 | 0.895 |
| expiro | 0.978 | 0.961 | 0.963 | 0.963 | 0.969 | 0.944 |
| flystudio | 0.921 | 0.901 | 0.904 | 0.893 | 0.895 | 0.661 |
| virut | 0.930 | 0.900 | 0.895 | 0.890 | 0.878 | 0.742 |
| floxif | 0.984 | 0.944 | 0.956 | 0.954 | 0.959 | 0.917 |
| blackmoon | 0.926 | 0.909 | 0.911 | 0.900 | 0.888 | 0.708 |

Validation→test change (macro-F1): LightGBM +0.004, MLP +0.008, CNN +0.007, LSTM +0.003, Transformer +0.003, CNN no dense −0.015. Per family, the direction is the same for every model (better on test: upatre, wacatac, expiro, floxif; worse: glupteba, virut, blackmoon, cosmu, flystudio). virut drops most for the sequence/attention models (LSTM −0.040, Transformer −0.046).

Most common test mistakes (% of true family; LightGBM/MLP/CNN/LSTM/Transformer): blackmoon→wacatac 5.8/4.6/4.0/5.1/5.4; flystudio→wacatac 6.1/5.5/4.8/5.0/3.8; virut→wacatac 3.9/4.6/4.5/3.8/3.6; blackmoon→flystudio 3.7/3.7/3.2/4.0/4.6; glupteba→wacatac 3.9/3.0/3.6/4.0/3.5; wacatac→virut 1.4/2.5/3.0/3.3/5.1; floxif→wacatac 1.9/2.4/1.8/4.8/2.7.

### Key findings (for the slides and report)
1. **LightGBM wins (0.962). All four deep models land within half a point of each other (0.942–0.947)**, 1.5–2 points behind. CNN is nominally the best deep model on test; the differences between deep models are about the size of seed noise. Architecture and tuning matter far less than the model family (trees vs neural nets) on EMBER's tabular features.
2. **The gap is concentrated in small or ambiguous families** (wacatac, flystudio, virut, floxif, blackmoon); easy families are tied across all models.
3. **wacatac is the error sink for every model**: most top confusions are other families predicted *as* wacatac, at similar rates for all five models → a label problem. Wacatac is Microsoft Defender's generic, often ML-based ("!ml") detection name rather than one analyzed family. Label-quality limitation of AV-derived datasets; future work: drop or merge it.
4. **Drift is a property of the data**: every family shifts in the same direction for every model.
5. **Ablations:** the CNN's dense branch is essential (−8.9 points without it), and the entropy-only CNN is the most drift-sensitive model; LSTM group order makes no difference.
6. **Efficiency (same GPU):** MLP is fastest to train (28 s/run) and run, the LSTM is the smallest (0.6M params), the Transformer is slowest to train (110 s) — no deep model buys accuracy with its extra complexity.
7. **Lower learning rate mainly bought stability** for the MLP (seed spread 0.7 → 0.1–0.2 points); the LSTM was the most robust to learning rate in the search.
8. **Data duplication** (above) — disclose it; metrics are unaffected, counts halved.
9. blackmoon↔flystudio confusion (3–5% for every model) — possible vendor label overlap; one MalwareBazaar Blackmoon sample also carries a "Flystudio" tag. Don't claim without more checking.

## Models
1. **MLP** — Linear→ReLU→Dropout blocks.
2. **CNN** — byte-entropy histogram (columns 263–518) as a 1×16×16 grid: Conv→ReLU→Conv→ReLU→MaxPool (8×8) → Conv(2×filters)→ReLU→MaxPool (4×4) → flatten → Linear 128. Dense branch: other 2,312 columns → Linear 256. Concatenate → Linear 128 → Linear 10. Dropout after each dense layer.
3. **LSTM** — 12 feature groups as 12 time steps, each projected by its own Linear → 128 + ReLU; unidirectional LSTM; classify the final hidden state. Default order: general, header, data directories, rich header, Authenticode, PE warnings → sections → imports, exports → strings → byte histogram, byte-entropy histogram.
4. **Transformer** — 12 feature groups → 12 tokens via per-group projections; learned [CLS] token; pre-norm TransformerEncoder; classify from [CLS]; no position embedding.

**Feature column layout (2,568 total, in order):** general (7), byte histogram (256), byte-entropy histogram (256), strings (177), header (224), sections (1,282), imports (129), exports (74), data directories (34), rich header (33), Authenticode (8), PE format warnings (88).

## Final presentation
- **10 min presentation + 2 min Q&A**.
- Highlights: temporal split, drift analysis, ablations, wacatac label-quality finding.
- Slide file naming: `MMDD-PresentationNumber.pptx` (e.g. `1202-2.pptx`).
- Draft outline (~11 slides): title · problem · dataset & 10 families (corrected counts) · family selection + temporal split · pipeline & training setup · the four models · overall results (macro-F1 dot plot) · per-family F1 (heatmap) + wacatac · drift (heatmap) · ablations · takeaways/limitations (incl. duplication)/future work.

## Grading (from the course handout)
Proposal presentation 30% · Final presentation 30% · Final report 40%.

## Open items
- Build the final presentation deck (.pptx), then the final report.
