# Results analysis

Deep models: mean ± std over the final seeds. LightGBM: single run.

## Overall results

| Model | Runs | Val macro-F1 | Test macro-F1 | Test accuracy | Test weighted-F1 | Parameters | Train s (per run) | Inference ms/sample |
|---|---|---|---|---|---|---|---|---|
| LightGBM | 1 | 0.9580 | 0.9622 | 0.9866 | 0.9867 | — | 300 | 0.0053 |
| MLP | 3 | 0.9373 ± 0.0021 | 0.9450 ± 0.0011 | 0.9790 ± 0.0003 | 0.9791 ± 0.0003 | 4,740,106 | 28 | 0.0002 |
| Transformer | 3 | 0.9385 ± 0.0022 | 0.9417 ± 0.0022 | 0.9784 ± 0.0008 | 0.9785 ± 0.0007 | 926,730 | 110 | 0.0010 |

## Per-family test F1

| Family | LightGBM | MLP | Transformer |
|---|---|---|---|
| berbew | 0.999 | 0.999 | 0.999 |
| cosmu | 0.990 | 0.984 | 0.983 |
| wacatac | 0.936 | 0.900 | 0.892 |
| upatre | 0.990 | 0.986 | 0.986 |
| glupteba | 0.968 | 0.967 | 0.968 |
| expiro | 0.978 | 0.961 | 0.969 |
| flystudio | 0.921 | 0.901 | 0.895 |
| virut | 0.930 | 0.900 | 0.878 |
| floxif | 0.984 | 0.944 | 0.959 |
| blackmoon | 0.926 | 0.909 | 0.888 |

## Validation → test change in F1 (negative = worse on the newer test period)

| Family | LightGBM | MLP | Transformer |
|---|---|---|---|
| berbew | +0.002 | +0.002 | +0.002 |
| cosmu | -0.006 | -0.009 | -0.013 |
| wacatac | +0.033 | +0.033 | +0.029 |
| upatre | +0.033 | +0.037 | +0.041 |
| glupteba | -0.027 | -0.027 | -0.025 |
| expiro | +0.026 | +0.031 | +0.035 |
| flystudio | -0.009 | -0.011 | -0.006 |
| virut | -0.018 | -0.030 | -0.046 |
| floxif | +0.020 | +0.066 | +0.048 |
| blackmoon | -0.013 | -0.015 | -0.035 |
| **macro-F1** | **+0.004** | **+0.008** | **+0.003** |

## Most common test mistakes (% of the true family's samples; union of each model's top 5)

| True family | Predicted as | LightGBM | MLP | Transformer |
|---|---|---|---|---|
| blackmoon | wacatac | 5.81% | 4.57% | 5.38% |
| flystudio | wacatac | 6.07% | 5.51% | 3.84% |
| virut | wacatac | 3.94% | 4.58% | 3.55% |
| blackmoon | flystudio | 3.71% | 3.66% | 4.57% |
| glupteba | wacatac | 3.87% | 2.95% | 3.52% |
| wacatac | virut | 1.37% | 2.52% | 5.07% |
| wacatac | floxif | 0.52% | 2.99% | 1.80% |
