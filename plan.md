# Malware Family Classification with EMBER2024

## Problem and objective

Identifying a malware family can help defenders connect a malicious file to known capabilities and response procedures. Family membership provides context, but does not prove which behaviors a particular file performs.

We will compare MLP, CNN, LSTM, and Transformer models, plus a LightGBM baseline, on the same malicious Win32 cohort. The research question is: **Which architecture best balances macro-F1 and computational cost when classifying newer malware from families observed during training?**

This is closed-set classification among 10 known families. It does not evaluate malware detection, unknown-family recognition, or performance across all malware families.

## Dataset and family selection

- Use EMBER2024 static features for Win32 files only.
- Keep records with `file_type == "Win32"`, `label == 1`, and a nonempty family label.
- Exclude the separate challenge set from the main experiment.
- Choose the 10 most frequent eligible families using the fitting split only. Break count ties alphabetically, then freeze a family-to-ID mapping shared by every model.
- Retain those families in fitting, validation, and test data. Do not replace families based on validation or test support.
- Report retained and excluded counts, per-family support, and the limitation that automated family annotations may contain errors.

The initial filtering utility is `scripts/filter_top_families.py`. It preserves raw records and writes a manifest defining the family targets. The original binary `label` remains 1 for every retained record; encode `family` using the manifest to obtain targets 0–9.

## Temporal splits and data checks

Preserve the official EMBER2024 temporal train/test boundary:

| Split | Source | Purpose |
| --- | --- | --- |
| Fitting | First 44 official training weeks | Family selection, preprocessing, class weights, model fitting |
| Validation | Last 8 official training weeks | Tuning and checkpoint selection |
| Test | All 12 official test weeks | Final evaluation after configurations are frozen |

Eight weeks is approximately 15.4% of the training period. We use whole weeks for reproducibility rather than exactly 15% of records.

Before freezing the cohort:

- Confirm shard completeness, required fields, feature dimensions, and submission timestamps consistent with the temporal periods. Do not split on PE compilation timestamps.
- Audit exact SHA-256 duplicates within and across splits. If duplicates occur, keep the earliest observation, resolve conflicting annotations explicitly, and regenerate the cohort and manifest before training.
- Check fitting and validation support. If validation cannot support meaningful 10-class tuning, revise and document the protocol using development data before test evaluation.
- Keep test labels out of model development. Generate final test support statistics after the protocol is frozen; report sparse support without redesigning the cohort.

The existing filter performs initial selection and splitting. Duplicate auditing, timestamp verification, vectorization, and preprocessing remain separate preparation tasks.

## Features and preprocessing

All primary models receive the same static feature information from the EMBER feature version 3 extractor; only its representation changes across architectures.

- Include general file information, byte histogram, byte-entropy histogram, strings, headers, sections, imports, exports, data directories, Rich header, Authenticode information, and PE parsing warnings.
- Record extractor version, vector dimensions, feature-group boundaries, and a transformation specification for each block.
- Exclude family annotations, binary labels, family confidence, detection ratios, behavior/threat tags, file hashes, collection dates, and other annotation or collection metadata from inputs. Retain hashes and submission dates separately for auditing.
- Preserve extractor histogram normalization. Apply `log1p` only to explicitly identified nonnegative counts or magnitudes, never blindly to signed hashed features, flags, or categorical encodings.
- Standardize continuous neural inputs using fitting statistics; preserve binary indicators. Use a documented rule for non-finite values and fit any replacement statistics on fitting data only.
- Compute class weights from fitting counts using `N / (K * n_c)`, with `K = 10`. Use the same weights for all neural models and equivalent sample weights for LightGBM.
- Verify finite transformed inputs. Save preprocessing parameters, class weights, and the family mapping.

LightGBM may use vectors before neural standardization, but must receive the same feature information and cohort.

## Models

### MLP: neural baseline

Feed the complete feature vector through fully connected layers with ReLU activations and dropout, followed by a 10-class output layer. Search hidden-layer count in `{2, 3, 4}` and width in `{256, 512, 1024}`.

### CNN: byte-entropy structure and feature fusion

Reshape the 256-value byte-entropy histogram into its original 16 × 16 layout: entropy bins by byte-value bins. Use a fixed two-layer convolutional branch with ReLU and pooling. Fuse its output with a small dense branch receiving all remaining features, then classify.

This histogram describes byte-value/entropy co-occurrence, not the file's byte sequence. Search filter count in `{32, 64, 128}` and kernel size in `{3 × 3, 5 × 5}`. Fix dense-branch dimensions before tuning.

### LSTM: feature-group sequence experiment

Treat each extractor feature group as a sequence step. Use separate learned group projections to a common dimension, process the sequence with an LSTM, and classify from the final hidden state. Include every feature group used by the other primary models; use extractor order as the fixed default.

EMBER features have no natural temporal order. This experiment tests an imposed sequential representation, not malware execution over time.

Search hidden size in `{64, 128, 256}` and layers in `{1, 2}`. Apply searched dropout after group projections and the final sequence representation; use inter-layer dropout only with two LSTM layers. Set projection width equal to hidden size.

### Transformer: interactions among feature groups

Use the same groups as the LSTM, separate learned projections, and learned group-identity embeddings. Apply Transformer encoder layers, mean-pool group outputs, and classify. Do not add temporal positional encodings.

Search embedding dimension in `{64, 128, 256}`, attention heads in `{2, 4, 8}`, and encoder layers in `{2, 3, 4}`. Every searched dimension is divisible by every searched head count. Fix feed-forward width at four times embedding dimension.

### LightGBM: tree baseline

Train a multiclass model from scratch on the identical cohort and family mapping. Downloaded benchmark weights are not the controlled baseline.

Run 12 random-search trials. Search learning rate in `{0.03, 0.1}`, leaves in `{31, 63, 127}`, minimum child samples in `{20, 100}`, and L2 regularization log-uniformly from `1e-5` to `1e-3`. Cap at 2,000 boosting rounds and stop after 100 rounds without improvement in validation macro-F1.

## Tuning and final runs

- Run 12 random-search trials per neural architecture, with a fixed search seed and a common training seed. Avoid duplicate configurations.
- Shared search space: learning rate `{1e-3, 3e-4, 1e-4}`, dropout `{0.1, 0.3, 0.5}`, and weight decay log-uniformly from `1e-5` to `1e-3`.
- Fix Adam, batch size 512, class-weighted cross-entropy, and a maximum of 30 epochs. Shuffle fitting records; do not combine class weighting with class-balanced resampling.
- Stop after five epochs without improved validation macro-F1 and restore the best checkpoint. Resolve trial-selection ties by lower validation loss, then earlier trial number.
- Save configurations, seeds, best epochs, validation scores, runtimes, and failures. Equal trial counts mean equal search opportunities, not equal compute; report total search time separately.
- Select each model's configuration by validation macro-F1 only.
- Retrain each selected configuration from scratch with three fixed seeds, keeping fitting and validation separate and applying the same checkpoint-selection rule. Use the analogous procedure for LightGBM.
- Freeze primary and ablation configurations before test evaluation. Report all three seeds as mean ± standard deviation; never choose a seed by test score.

Do not merge fitting and validation data for final training. Keeping validation separate preserves a consistent checkpoint-selection procedure.

## Evaluation and analysis

**Headline metric:** macro-F1 over the fixed set of 10 families, with zero-division values set to zero.

Also report accuracy, weighted-F1, per-family precision/recall/F1, and per-family sample support. Report class metrics across seeds. Produce raw and row-normalized confusion matrices for a predeclared representative seed shared across models.

Measure neural parameter counts, serialized model sizes for all models, training time, and inference efficiency. State hardware, device, software versions, thread counts, precision, warm-up procedure, and repeated measurement count. Measure batch-1 latency and batch-512 throughput. Report feature extraction/preprocessing separately and specify whether device-transfer time is included. Keep CPU and GPU timing comparisons explicit.

Analysis will examine:

- Per-family differences and frequently confused family pairs.
- Validation-to-test performance changes and weekly test results where support permits. Describe temporal generalization loss without attributing its cause solely to concept drift.
- Accuracy/efficiency tradeoffs relative to MLP and LightGBM.
- Limitations from class selection, annotation uncertainty, and sparse support. Three seeds measure training variability, not a confidence interval over future malware populations.

## Ablations

Use selected primary hyperparameters without additional search. Train each variant with the same three seeds; freeze definitions before final test evaluation.

- **LSTM order:** compare default order, reversed order, and one fixed random permutation shared across runs. Keep projections attached to their feature groups when permuting them.
- **CNN fusion:** compare the fused model with a histogram-only CNN. Removing the dense branch removes feature information, so interpret this as the contribution of remaining features rather than an isolated architectural effect.

Ablations are secondary analyses and do not determine the primary model winner.

## Deliverables and reproducibility

Save split manifests, audit results, source/extractor versions, feature schemas, preprocessing artifacts, mappings, configurations, seeds, checkpoints, logs, and final predictions. Keep generated datasets and large artifacts out of source control.

Deliver reproducible preparation/training/evaluation commands, a five-model results table, per-family results, confusion matrices, ablation results, report, slides, and a README with hardware requirements.

## Six-week schedule

| Week | Milestones | Owner | Status |
| --- | --- | --- | --- |
| 1 | Audit download; freeze cohort, splits, feature schema, and preprocessing; run initial LightGBM baseline | Both | Data downloaded; filter utility added |
| 2 | Implement models and shared training/evaluation; verify dimensions and finite inputs; overfit a small fitting subset; estimate search cost | Cooper: MLP, Transformer. Cameron: CNN, LSTM. Shared code: both | Planned |
| 3 | Run 12 tuning trials per model, including LightGBM; log validation results and compute | Each on own neural models; LightGBM: both | Planned |
| 4 | Select configurations; finish three-seed primary and ablation training; freeze evaluation protocol | Both | Planned |
| 5 | Evaluate test after configurations are frozen; analyze family errors, temporal results, and efficiency | Both | Planned |
| 6 | Finish report and slides; review limitations; clean code and README | Both | Planned |
