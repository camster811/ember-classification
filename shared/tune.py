"""
Week 3-4: random-search tuning and final 3-seed runs for the MLP and the Transformer.

Tuning (week 3), validation set only:
  python -m shared.tune --model mlp
  python -m shared.tune --model transformer
Runs 12 random trials, appends each to results/tuning_<model>.csv as it finishes,
and saves the best settings to results/best_config_<model>.json.
If it is interrupted, run the same command again: finished trials are skipped.

Final runs (week 4), the only time the test set is used:
  python -m shared.tune --model mlp --final

Models: mlp, transformer, cnn, lstm. Each model lives in training/train_<model>.py and must define
  train_model(config, X_train, y_train, X_val, y_val, class_weights, device, seed)
      -> (model, history, best_epoch)
where history is a list of {"epoch", "train_loss", "val_macro_f1"} dicts (see training/train_mlp.py).

Ablations (final runs only), e.g. the CNN without its dense branch:
  python -m shared.tune --model cnn_nodense --final --config-from cnn
loads training/ablations/train_cnn_nodense.py, reuses results/best_config_cnn.json, and saves
cnn_nodense_final_seed<N> results, which shared/analyze_results.py shows as their own row.
Retrains the best settings with seeds 1, 2, 3, scores validation + test,
and saves mean ± std to results/final_summary_<model>.json.
"""
import os
import csv
import json
import time
import random
import argparse
import importlib
import numpy as np
import torch
from training.train_mlp import get_device, load_split, predict
from shared.evaluate import evaluate, data_dir, results_dir

model_types = ["mlp", "transformer", "cnn", "lstm"]
num_trials = 12
search_seed = 2026        # fixed so the 12 sampled configs are the same every time
final_seeds = [1, 2, 3]

# Settings held fixed for every trial (from the proposal's tuning plan)
fixed_settings = {"batch_size": 512, "max_epochs": 30, "early_stopping_patience": 5}


def sample_config(model_type, shared_rng, own_rng):
    """
    Draw one random configuration from the proposal's search ranges.
    shared_rng gives learning rate, dropout and weight decay, so trial N gets the same
    three values for every model (a matched comparison). own_rng gives the CNN's and
    LSTM's architecture settings.
    """
    config = dict(fixed_settings)
    config["learning_rate"] = shared_rng.choice([1e-3, 3e-4, 1e-4])
    config["dropout"] = round(shared_rng.uniform(0.1, 0.5), 2)
    config["weight_decay"] = float(f"{10 ** shared_rng.uniform(-5, -3):.1e}")   # log-uniform 1e-5 to 1e-3

    # The MLP and Transformer take their two architecture draws from shared_rng
    # (this reproduces the original week-3 configs exactly). The CNN and LSTM make two
    # matching dummy draws so shared_rng stays in step, then use own_rng instead.
    if model_type == "mlp":
        config["num_hidden_layers"] = shared_rng.randint(2, 4)
        config["hidden_units"] = shared_rng.choice([256, 512, 1024])
    elif model_type == "transformer":
        config["token_size"] = 128
        config["num_heads"] = shared_rng.choice([2, 4, 8])
        config["num_layers"] = shared_rng.randint(2, 4)
    else:
        shared_rng.randrange(3)
        shared_rng.randrange(3)
        if model_type == "cnn":
            config["filters"] = own_rng.choice([32, 64, 128])
            config["kernel_size"] = own_rng.choice([3, 5])
        elif model_type == "lstm":
            config["hidden_size"] = own_rng.choice([64, 128, 256])
            config["num_layers"] = own_rng.randint(1, 2)
    return config


def sample_all_configs(model_type):
    """The same 12 configs every time the script runs (fixed seeds)."""
    shared_rng = random.Random(search_seed)
    own_rng = random.Random(search_seed + 1)
    return [sample_config(model_type, shared_rng, own_rng) for _ in range(num_trials)]


def get_train_model(model_type):
    """Load training/train_<model_type>.py (or training/ablations/) and return its train_model function."""
    for package in ("training", "training.ablations"):
        module_name = f"{package}.train_{model_type}"
        try:
            return importlib.import_module(module_name).train_model
        except ModuleNotFoundError as error:
            if error.name != module_name:   # a real missing dependency, not just "not in this folder"
                raise
    raise SystemExit(f"No train_{model_type}.py in training/ or training/ablations/")


def load_training_data(device):
    X_train, y_train = load_split("train", device)
    X_val, y_val = load_split("val", device)
    class_weights = torch.from_numpy(np.load(os.path.join(data_dir, "class_weights.npy"))).to(device)
    return X_train, y_train, X_val, y_val, class_weights


def finished_trials(csv_path):
    """Trial numbers already saved in the CSV (lets an interrupted search resume)."""
    if not os.path.isfile(csv_path):
        return set()
    with open(csv_path) as csv_file:
        return {int(row["trial"]) for row in csv.DictReader(csv_file)}


def run_search(model_type, device):
    csv_path = os.path.join(results_dir, f"tuning_{model_type}.csv")
    all_configs = sample_all_configs(model_type)
    already_done = finished_trials(csv_path)

    X_train, y_train, X_val, y_val, class_weights = load_training_data(device)
    train_model = get_train_model(model_type)

    for trial_number, config in enumerate(all_configs, start=1):
        if trial_number in already_done:
            print(f"Trial {trial_number} already done, skipping")
            continue
        print(f"\n===== {model_type} trial {trial_number}/{num_trials} =====")
        print("Config:", config)

        start_time = time.time()
        model, history, best_epoch = train_model(config, X_train, y_train, X_val, y_val,
                                                 class_weights, device, seed=0)
        row = {
            "trial": trial_number,
            **{key: value for key, value in config.items() if key not in fixed_settings},
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "val_macro_f1": round(max(entry["val_macro_f1"] for entry in history), 5),
            "train_seconds": round(time.time() - start_time, 1),
            "num_parameters": sum(parameter.numel() for parameter in model.parameters()),
        }

        # Append right away, so finished trials survive a crash or Ctrl+C
        write_header = not os.path.isfile(csv_path)
        with open(csv_path, "a", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- Pick the best trial by validation macro-F1 ----
    with open(csv_path) as csv_file:
        rows = list(csv.DictReader(csv_file))
    rows.sort(key=lambda row: float(row["val_macro_f1"]), reverse=True)
    best_row = rows[0]
    best_config = all_configs[int(best_row["trial"]) - 1]

    with open(os.path.join(results_dir, f"best_config_{model_type}.json"), "w") as config_file:
        json.dump({"trial": int(best_row["trial"]), "val_macro_f1": float(best_row["val_macro_f1"]),
                   "config": best_config}, config_file, indent=2)

    print(f"\n===== {model_type} search results (best first) =====")
    for row in rows:
        print(f"trial {int(row['trial']):2d}  val macro-F1 {float(row['val_macro_f1']):.4f}  "
              f"best epoch {row['best_epoch']:>2}  {float(row['train_seconds']):6.0f}s")
    print(f"\nBest: trial {best_row['trial']}, config {best_config}")
    print(f"Saved results/tuning_{model_type}.csv and results/best_config_{model_type}.json")


def run_final(model_type, device, config_source):
    config_path = os.path.join(results_dir, f"best_config_{config_source}.json")
    with open(config_path) as config_file:
        config = json.load(config_file)["config"]
    print("Final runs with config:", config)

    X_train, y_train, X_val, y_val, class_weights = load_training_data(device)
    X_test, y_test = load_split("test", device)
    train_model = get_train_model(model_type)

    scores = {"val": [], "test": []}
    for seed in final_seeds:
        print(f"\n===== {model_type} final run, seed {seed} =====")
        start_time = time.time()
        model, history, best_epoch = train_model(config, X_train, y_train, X_val, y_val,
                                                 class_weights, device, seed)
        train_seconds = time.time() - start_time

        model_name = f"{model_type}_final_seed{seed}"
        torch.save(model.state_dict(), os.path.join(results_dir, f"{model_name}.pt"))
        extra_info = {"config": config, "seed": seed, "device": str(device),
                      "num_parameters": sum(parameter.numel() for parameter in model.parameters()),
                      "train_seconds": round(train_seconds, 1), "best_epoch": best_epoch,
                      "history": history}

        for split_name, X_eval, y_eval in [("val", X_val, y_val), ("test", X_test, y_test)]:
            start_time = time.time()
            predictions = predict(model, X_eval)
            inference_seconds = time.time() - start_time
            results = evaluate(y_eval.cpu().numpy(), predictions, model_name, split_name,
                               extra_info={**extra_info,
                                           "inference_seconds": round(inference_seconds, 3),
                                           "inference_ms_per_sample": round(1000 * inference_seconds / len(y_eval), 5)})
            scores[split_name].append(results)

    # ---- Mean ± std across the 3 seeds ----
    summary = {"model": model_type, "config": config, "seeds": final_seeds}
    print(f"\n===== {model_type} final results ({len(final_seeds)} seeds, mean ± std) =====")
    for split_name, split_results in scores.items():
        for metric in ["macro_f1", "accuracy", "weighted_f1"]:
            values = np.array([result[metric] for result in split_results])
            summary[f"{split_name}_{metric}_mean"] = round(float(values.mean()), 4)
            summary[f"{split_name}_{metric}_std"] = round(float(values.std(ddof=1)), 4)
            print(f"{split_name:<5} {metric:<12} {values.mean():.4f} ± {values.std(ddof=1):.4f}")

    with open(os.path.join(results_dir, f"final_summary_{model_type}.json"), "w") as summary_file:
        json.dump(summary, summary_file, indent=2)
    print(f"Saved results/final_summary_{model_type}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="mlp, transformer, cnn, lstm (or an ablation name with --final)")
    parser.add_argument("--final", action="store_true", help="week 4: 3-seed runs of the best config, with test")
    parser.add_argument("--config-from", default=None,
                        help="final runs only: use best_config_<this>.json (for ablations)")
    args = parser.parse_args()
    if not args.final and args.model not in model_types:
        parser.error(f"the search only knows {model_types}; ablations use --final --config-from")

    os.makedirs(results_dir, exist_ok=True)
    device = get_device()
    total_start = time.time()
    if args.final:
        run_final(args.model, device, args.config_from or args.model)
    else:
        run_search(args.model, device)
    print(f"Total time: {(time.time() - total_start) / 60:.1f} min")
