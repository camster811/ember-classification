"""
Week 5: cross-model error analysis.

Reads every final result file in results/:
  - lightgbm_baseline_val.json / lightgbm_baseline_test.json   (single run)
  - <model>_final_seed<N>_val.json / _test.json                (from tune.py --final)
so Cameron's CNN and LSTM are picked up automatically once their files are in results/.

Writes to results/analysis/:
  analysis_report.md          all tables below, ready to paste into the report
  summary.csv                 macro-F1 / accuracy / weighted-F1 (mean ± std), size, speed
  per_family_f1.csv           per-family F1 for every model, val and test
  drift.csv                   per-family F1 change from validation to test
  confusion_pairs.csv         most common "true family -> predicted family" mistakes
  macro_f1_by_model.png       dot plot with seed error bars
  per_family_test_f1.png      heatmap: family x model
  drift_heatmap.png           heatmap: test F1 minus val F1

Run:  python -m shared.analyze_results
"""
import os
import re
import csv
import glob
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from shared.evaluate import results_dir, load_family_names

analysis_dir = os.path.join(results_dir, "analysis")
model_order = ["lightgbm_baseline", "mlp", "cnn", "lstm", "transformer",
               "cnn_nodense", "lstm_reversed", "lstm_shuffled"]   # ablations listed after the main models
display_names = {"lightgbm_baseline": "LightGBM", "mlp": "MLP", "cnn": "CNN",
                 "lstm": "LSTM", "transformer": "Transformer",
                 "cnn_nodense": "CNN (no dense)", "lstm_reversed": "LSTM (reversed)",
                 "lstm_shuffled": "LSTM (shuffled)"}
top_pairs_per_model = 5

# Colors: sequential blue for magnitude, blue <-> gray <-> red for change, near-black / gray for text
blue_ramp = LinearSegmentedColormap.from_list("blue", ["#f5f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
change_ramp = LinearSegmentedColormap.from_list("change", ["#b42a2b", "#ec4647", "#f5b3b3", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])
text_primary, text_secondary = "#191919", "#666666"
series_colors = {"val": "#257de0", "test": "#f47230"}


def display_name(model):
    return display_names.get(model, model)


# ---------------------------------------------------------------- loading
def find_result_files():
    """Group result JSON files as {model: {"val": [runs], "test": [runs]}}."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        file_name = os.path.basename(path)[:-len(".json")]
        baseline_match = re.fullmatch(r"(lightgbm_baseline)_(val|test)", file_name)
        final_match = re.fullmatch(r"(.+)_final_seed\d+_(val|test)", file_name)
        match = baseline_match or final_match
        if not match:
            continue   # skips first-run files, tuning files, best configs, summaries
        model, split_name = match.group(1), match.group(2)
        with open(path) as result_file:
            runs.setdefault(model, {"val": [], "test": []})[split_name].append(json.load(result_file))

    complete = {model: splits for model, splits in runs.items() if splits["val"] and splits["test"]}
    known = [model for model in model_order if model in complete]
    extra = sorted(model for model in complete if model not in model_order)   # e.g. ablation variants
    return {model: complete[model] for model in known + extra}


def summarize_model(split_runs, family_names):
    """Mean/std of each metric across seeds, per-family F1 means, and summed confusion matrix."""
    summary = {}
    for metric in ["macro_f1", "accuracy", "weighted_f1"]:
        values = np.array([run[metric] for run in split_runs])
        summary[metric] = (values.mean(), values.std(ddof=1) if len(values) > 1 else None)
    summary["per_family_f1"] = {name: np.mean([run["per_family"][name]["f1"] for run in split_runs])
                                for name in family_names}
    summary["confusion"] = np.sum([np.array(run["confusion_matrix"]) for run in split_runs], axis=0)
    summary["num_runs"] = len(split_runs)
    return summary


def format_score(mean_and_std):
    mean, std = mean_and_std
    return f"{mean:.4f}" if std is None else f"{mean:.4f} ± {std:.4f}"


# ---------------------------------------------------------------- tables
def write_csv(path, header, rows):
    with open(path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(header)
        writer.writerows(rows)


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def build_summary_rows(models, summaries):
    rows = []
    for model, splits in models.items():
        test_run = splits["test"][0]
        params = test_run.get("num_parameters")
        train_seconds = np.mean([run.get("train_seconds", np.nan) for run in splits["test"]])
        inference_ms = np.mean([run.get("inference_ms_per_sample", np.nan) for run in splits["test"]])
        rows.append([
            display_name(model), summaries[model]["test"]["num_runs"],
            format_score(summaries[model]["val"]["macro_f1"]),
            format_score(summaries[model]["test"]["macro_f1"]),
            format_score(summaries[model]["test"]["accuracy"]),
            format_score(summaries[model]["test"]["weighted_f1"]),
            f"{params:,}" if params else "—",
            f"{train_seconds:.0f}",
            f"{inference_ms:.4f}",
        ])
    header = ["Model", "Runs", "Val macro-F1", "Test macro-F1", "Test accuracy", "Test weighted-F1",
              "Parameters", "Train s (per run)", "Inference ms/sample"]
    return header, rows


def top_confusion_pairs(confusion, family_names, count):
    """Largest off-diagonal cells, as % of the true family's samples."""
    row_totals = confusion.sum(axis=1)
    pairs = []
    for true_index, true_name in enumerate(family_names):
        for predicted_index, predicted_name in enumerate(family_names):
            if true_index != predicted_index and confusion[true_index, predicted_index] > 0:
                percent = 100 * confusion[true_index, predicted_index] / max(row_totals[true_index], 1)
                pairs.append((true_name, predicted_name, percent))
    return sorted(pairs, key=lambda pair: pair[2], reverse=True)[:count]


# ---------------------------------------------------------------- figures
def style_axis(axis):
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(colors=text_secondary, length=0)


def plot_macro_f1(models, summaries, output_path):
    """Dot plot: one row per model, val and test means with seed std as error bars."""
    names = [display_name(model) for model in models]
    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(8, 0.6 * len(names) + 1.6))
    for offset, split_name in [(-0.12, "val"), (0.12, "test")]:
        means = [summaries[model][split_name]["macro_f1"][0] for model in models]
        stds = [summaries[model][split_name]["macro_f1"][1] or 0 for model in models]
        axis.errorbar(means, positions + offset, xerr=stds, fmt="o", markersize=8, color=series_colors[split_name],
                      ecolor=series_colors[split_name], elinewidth=2, capsize=4,
                      markeredgecolor="#ffffff", markeredgewidth=2,
                      label="Validation" if split_name == "val" else "Test")
    axis.set_yticks(positions, names, color=text_primary)
    axis.invert_yaxis()
    axis.set_xlabel("Macro-F1 (mean ± std across seeds)", color=text_secondary)
    axis.grid(axis="x", color="#e6e6e6", linewidth=1)
    axis.set_axisbelow(True)
    style_axis(axis)
    axis.legend(frameon=False, loc="lower right", labelcolor=text_primary)
    axis.set_title("Macro-F1 by model", color=text_primary, loc="left")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_heatmap(values, row_labels, column_labels, colormap, norm, value_format, title, color_label, output_path,
                 dark_text_threshold):
    figure, axis = plt.subplots(figsize=(1.3 * len(column_labels) + 3, 0.5 * len(row_labels) + 1.8))
    image = axis.imshow(values, cmap=colormap, norm=norm, aspect="auto")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            use_white = dark_text_threshold(value)
            axis.text(column, row, value_format(value), ha="center", va="center", fontsize=9,
                      color="#ffffff" if use_white else text_primary)
    axis.set_xticks(range(len(column_labels)), column_labels, color=text_primary)
    axis.set_yticks(range(len(row_labels)), row_labels, color=text_primary)
    axis.xaxis.tick_top()
    style_axis(axis)
    color_bar = figure.colorbar(image, ax=axis, fraction=0.04, pad=0.03)
    color_bar.set_label(color_label, color=text_secondary)
    color_bar.outline.set_visible(False)
    axis.set_title(title, color=text_primary, loc="left", pad=28)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    os.makedirs(analysis_dir, exist_ok=True)
    family_names = load_family_names()
    models = find_result_files()
    if not models:
        raise SystemExit("No final result files found in results/")
    print("Models found:", ", ".join(f"{display_name(m)} ({len(s['test'])} run(s))" for m, s in models.items()))

    summaries = {model: {split_name: summarize_model(runs, family_names) for split_name, runs in splits.items()}
                 for model, splits in models.items()}
    model_labels = [display_name(model) for model in models]
    report = ["# Results analysis", "",
              "Deep models: mean ± std over the final seeds. LightGBM: single run.", ""]

    # 1. Overall summary
    header, rows = build_summary_rows(models, summaries)
    write_csv(os.path.join(analysis_dir, "summary.csv"), header, rows)
    report += ["## Overall results", "", markdown_table(header, rows), ""]
    plot_macro_f1(models, summaries, os.path.join(analysis_dir, "macro_f1_by_model.png"))

    # 2. Per-family F1 (test and val)
    test_f1 = np.array([[summaries[model]["test"]["per_family_f1"][name] for model in models] for name in family_names])
    val_f1 = np.array([[summaries[model]["val"]["per_family_f1"][name] for model in models] for name in family_names])
    family_rows = [[name] + [f"{value:.3f}" for value in test_f1[index]] for index, name in enumerate(family_names)]
    write_csv(os.path.join(analysis_dir, "per_family_f1.csv"),
              ["family"] + [f"{label} test" for label in model_labels] + [f"{label} val" for label in model_labels],
              [[name] + [f"{v:.4f}" for v in test_f1[i]] + [f"{v:.4f}" for v in val_f1[i]]
               for i, name in enumerate(family_names)])
    report += ["## Per-family test F1", "", markdown_table(["Family"] + model_labels, family_rows), ""]

    lowest_f1 = np.floor(test_f1.min() * 100) / 100
    plot_heatmap(test_f1, family_names, model_labels, blue_ramp, plt.Normalize(lowest_f1, 1.0),
                 lambda value: f"{value:.3f}", "Per-family test F1", "F1",
                 os.path.join(analysis_dir, "per_family_test_f1.png"),
                 dark_text_threshold=lambda value: value > lowest_f1 + 0.6 * (1.0 - lowest_f1))

    # 3. Drift: test F1 minus validation F1 (negative = got worse on newer data)
    change = test_f1 - val_f1
    change_rows = [[name] + [f"{value:+.3f}" for value in change[index]] for index, name in enumerate(family_names)]
    macro_change = [summaries[m]["test"]["macro_f1"][0] - summaries[m]["val"]["macro_f1"][0] for m in models]
    change_rows.append(["**macro-F1**"] + [f"**{value:+.3f}**" for value in macro_change])
    write_csv(os.path.join(analysis_dir, "drift.csv"), ["family"] + model_labels,
              [[name] + [f"{v:+.4f}" for v in change[i]] for i, name in enumerate(family_names)]
              + [["macro_f1"] + [f"{v:+.4f}" for v in macro_change]])
    report += ["## Validation → test change in F1 (negative = worse on the newer test period)", "",
               markdown_table(["Family"] + model_labels, change_rows), ""]

    largest_change = max(abs(change).max(), 0.01)
    plot_heatmap(change, family_names, model_labels, change_ramp,
                 TwoSlopeNorm(vmin=-largest_change, vcenter=0.0, vmax=largest_change),
                 lambda value: f"{value:+.3f}", "Change in F1 from validation to test", "test F1 − val F1",
                 os.path.join(analysis_dir, "drift_heatmap.png"),
                 dark_text_threshold=lambda value: abs(value) > 0.6 * largest_change)

    # 4. Most common mistakes on the test set
    pair_rows, all_pairs = [], set()
    for model in models:
        for true_name, predicted_name, percent in top_confusion_pairs(summaries[model]["test"]["confusion"],
                                                                      family_names, top_pairs_per_model):
            pair_rows.append([display_name(model), true_name, predicted_name, f"{percent:.2f}"])
            all_pairs.add((true_name, predicted_name))
    write_csv(os.path.join(analysis_dir, "confusion_pairs.csv"),
              ["model", "true_family", "predicted_as", "percent_of_true_family"], pair_rows)

    # Same pairs across every model, to see which mistakes are shared
    shared_rows = []
    for true_name, predicted_name in all_pairs:
        true_index, predicted_index = family_names.index(true_name), family_names.index(predicted_name)
        percents = []
        for model in models:
            confusion = summaries[model]["test"]["confusion"]
            percents.append(100 * confusion[true_index, predicted_index] / max(confusion[true_index].sum(), 1))
        shared_rows.append((true_name, predicted_name, percents))
    shared_rows.sort(key=lambda row: np.mean(row[2]), reverse=True)
    report += [f"## Most common test mistakes (% of the true family's samples; union of each model's top {top_pairs_per_model})", "",
               markdown_table(["True family", "Predicted as"] + model_labels,
                              [[t, p] + [f"{v:.2f}%" for v in percents] for t, p, percents in shared_rows]), ""]

    with open(os.path.join(analysis_dir, "analysis_report.md"), "w") as report_file:
        report_file.write("\n".join(report))
    print("\n".join(report))
    print(f"\nSaved tables and figures to {analysis_dir}")
