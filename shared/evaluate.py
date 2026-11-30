"""
Shared evaluation for every model in the project (LightGBM baseline, MLP, CNN, LSTM, Transformer).

Usage from any training script:
    from shared.evaluate import evaluate
    results = evaluate(y_true, y_pred, model_name="mlp", split_name="val",
                       extra_info={"train_seconds": 812.4, "num_parameters": 1_234_567})

Each call saves to results/<model_name>_<split_name>.json and a confusion-matrix PNG.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")   # save figures without needing a display (works in WSL)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Paths are relative to the repo root (the folder above shared/)
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(repo_root, "data", "prepared")
results_dir = os.path.join(repo_root, "results")

# Single-hue blue ramp (light -> dark) for the confusion-matrix heatmap
blue_ramp = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def load_family_names():
    """Family names in label order (label 0 = first name)."""
    with open(os.path.join(data_dir, "dataset_info.json")) as info_file:
        return json.load(info_file)["families"]


def save_confusion_matrix_plot(matrix, family_names, title, output_path):
    """Heatmap where each row shows how a true family's samples were classified (rows sum to 100%)."""
    row_totals = matrix.sum(axis=1, keepdims=True)
    row_percent = matrix / np.maximum(row_totals, 1) * 100

    figure, axis = plt.subplots(figsize=(9, 7.5))
    image = axis.imshow(row_percent, cmap=blue_ramp, vmin=0, vmax=100)

    # Percent in each cell; white text on dark cells, near-black on light cells
    for true_index in range(len(family_names)):
        for predicted_index in range(len(family_names)):
            value = row_percent[true_index, predicted_index]
            text_color = "#ffffff" if value > 55 else "#191919"
            label = f"{value:.0f}" if value >= 0.5 else ""
            axis.text(predicted_index, true_index, label, ha="center", va="center",
                      fontsize=8, color=text_color)

    axis.set_xticks(range(len(family_names)), family_names, rotation=45, ha="right")
    axis.set_yticks(range(len(family_names)), family_names)
    axis.set_xlabel("Predicted family", color="#666666")
    axis.set_ylabel("True family", color="#666666")
    axis.set_title(title, color="#191919")
    for spine in axis.spines.values():
        spine.set_visible(False)
    color_bar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    color_bar.set_label("% of true family", color="#666666")
    color_bar.outline.set_visible(False)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def evaluate(y_true, y_pred, model_name, split_name, extra_info=None):
    """
    Compute every metric in the evaluation plan, print a summary, save JSON + confusion matrix.

    y_true, y_pred: integer labels 0-9
    model_name: e.g. "lightgbm_baseline", "mlp", "transformer_seed1"
    split_name: "val" or "test"
    extra_info: optional dict (training time, inference time, parameter count, hyperparameters...)
    """
    os.makedirs(results_dir, exist_ok=True)
    family_names = load_family_names()
    all_labels = list(range(len(family_names)))

    per_family = classification_report(
        y_true, y_pred, labels=all_labels, target_names=family_names,
        output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=all_labels)

    results = {
        "model": model_name,
        "split": split_name,
        "num_samples": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=all_labels, average="weighted", zero_division=0)),
        "per_family": {name: {"precision": round(per_family[name]["precision"], 4),
                              "recall": round(per_family[name]["recall"], 4),
                              "f1": round(per_family[name]["f1-score"], 4),
                              "support": int(per_family[name]["support"])}
                       for name in family_names},
        "confusion_matrix": matrix.tolist(),   # rows = true family, columns = predicted
        "families": family_names,
    }
    if extra_info:
        results.update(extra_info)

    # Save results
    base_path = os.path.join(results_dir, f"{model_name}_{split_name}")
    with open(base_path + ".json", "w") as results_file:
        json.dump(results, results_file, indent=2)
    save_confusion_matrix_plot(
        matrix, family_names,
        f"{model_name} — {split_name} (macro-F1 {results['macro_f1']:.3f})",
        base_path + "_confusion.png")

    # Print summary
    print(f"\n=== {model_name} | {split_name} | {len(y_true):,} samples ===")
    print(f"macro-F1 {results['macro_f1']:.4f}   accuracy {results['accuracy']:.4f}   "
          f"weighted-F1 {results['weighted_f1']:.4f}")
    print(f"{'family':<12}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>10}")
    for name, scores in results["per_family"].items():
        print(f"{name:<12}{scores['precision']:>10.3f}{scores['recall']:>9.3f}"
              f"{scores['f1']:>8.3f}{scores['support']:>10,}")
    print(f"Saved {base_path}.json and _confusion.png")
    return results
