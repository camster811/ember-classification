"""
Steps 2-3: build the 10-family Win32 subset, make the temporal
train / validation / test split, log-scale and standardize the features
(fit on training data only), and save small .npy files for both models' code.

Run from the repo root:  python -m data_pipeline.prepare_data
"""
import os
import json
import numpy as np
import polars as pl

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(repo_root, "data")
output_dir = os.path.join(data_dir, "prepared")
num_features = 2568          # EMBER2024 feature vector length
validation_fraction = 0.15   # most recent 15% of the training period
chunk_size = 50_000          # rows processed at a time, keeps memory use low

# Top 10 training families that also have at least 1,000 test samples
# (sfone, grandoreiro and sinowal were skipped: almost none in the test period)
selected_families = [
    "berbew", "cosmu", "wacatac", "upatre", "glupteba",
    "expiro", "flystudio", "virut", "floxif", "blackmoon",
]
family_to_index = {name: index for index, name in enumerate(selected_families)}


def open_features(subset):
    """Memory-map X_<subset>.dat so it stays on disk until rows are used."""
    path = os.path.join(data_dir, f"X_{subset}.dat")
    features = np.memmap(path, dtype=np.float32, mode="r")
    return features.reshape(-1, num_features)


def find_selected_rows(subset):
    """Return row numbers, integer labels and submission dates for the 10 families."""
    path = os.path.join(data_dir, f"{subset}_metadata.parquet")
    metadata = pl.read_parquet(path).with_row_index("row")
    metadata = metadata.filter(pl.col("family").is_in(selected_families))

    rows = metadata["row"].to_numpy()
    labels = np.array([family_to_index[name] for name in metadata["family"]], dtype=np.int64)
    dates = metadata["first_submission_date"].to_numpy()
    return rows, labels, dates


def load_and_log_scale(all_features, rows):
    """Copy the chosen rows into memory and apply a sign-preserving log: sign(x) * log(1 + |x|)."""
    features = np.empty((len(rows), num_features), dtype=np.float32)
    for start in range(0, len(rows), chunk_size):
        chunk_rows = rows[start:start + chunk_size]
        chunk = np.asarray(all_features[chunk_rows], dtype=np.float32)
        chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0)
        features[start:start + len(chunk_rows)] = np.sign(chunk) * np.log1p(np.abs(chunk))
    return features


def compute_mean_and_std(features):
    """Column mean and std, computed in chunks so no full-size copy is made."""
    column_sum = np.zeros(num_features, dtype=np.float64)
    column_sum_of_squares = np.zeros(num_features, dtype=np.float64)
    for start in range(0, len(features), chunk_size):
        chunk = features[start:start + chunk_size].astype(np.float64)
        column_sum += chunk.sum(axis=0)
        column_sum_of_squares += (chunk ** 2).sum(axis=0)

    mean = column_sum / len(features)
    variance = np.maximum(column_sum_of_squares / len(features) - mean ** 2, 0.0)
    std = np.sqrt(variance)
    std[std < 1e-8] = 1.0   # constant columns: avoid dividing by zero
    return mean.astype(np.float32), std.astype(np.float32)


def standardize_in_place(features, mean, std):
    """Subtract the training mean and divide by the training std, chunk by chunk."""
    for start in range(0, len(features), chunk_size):
        features[start:start + chunk_size] -= mean
        features[start:start + chunk_size] /= std


def save_split(name, features, labels):
    np.save(os.path.join(output_dir, f"X_{name}.npy"), features)
    np.save(os.path.join(output_dir, f"y_{name}.npy"), labels)
    print(f"Saved {name}: {features.shape}, {features.nbytes / 1e9:.1f} GB")


def count_per_family(labels):
    counts = np.bincount(labels, minlength=len(selected_families))
    return {name: int(count) for name, count in zip(selected_families, counts)}


if __name__ == "__main__":
    os.makedirs(output_dir, exist_ok=True)

    # ---- Temporal split of the training period into train / validation ----
    train_rows, train_labels, train_dates = find_selected_rows("train")
    order_by_date = np.argsort(train_dates, kind="stable")
    num_validation = int(len(order_by_date) * validation_fraction)

    # Sort positions again so rows are read from disk in order (much faster)
    fit_positions = np.sort(order_by_date[:-num_validation])
    validation_positions = np.sort(order_by_date[-num_validation:])
    validation_start_date = train_dates[order_by_date[-num_validation]]
    print("Training dates:", train_dates.min(), "to", train_dates.max())
    print("Validation starts at:", validation_start_date)

    train_features_on_disk = open_features("train")

    # ---- Train split: fit the scaler here only ----
    X_train = load_and_log_scale(train_features_on_disk, train_rows[fit_positions])
    y_train = train_labels[fit_positions]
    mean, std = compute_mean_and_std(X_train)
    standardize_in_place(X_train, mean, std)
    save_split("train", X_train, y_train)
    del X_train

    # ---- Validation split: reuse the training mean/std ----
    X_val = load_and_log_scale(train_features_on_disk, train_rows[validation_positions])
    y_val = train_labels[validation_positions]
    standardize_in_place(X_val, mean, std)
    save_split("val", X_val, y_val)
    del X_val

    # ---- Test split (EMBER's newer test period): reuse the training mean/std ----
    test_rows, y_test, test_dates = find_selected_rows("test")
    X_test = load_and_log_scale(open_features("test"), test_rows)
    standardize_in_place(X_test, mean, std)
    save_split("test", X_test, y_test)
    del X_test

    # ---- Scaler, class weights and dataset statistics ----
    np.savez(os.path.join(output_dir, "scaler.npz"), mean=mean, std=std)

    # "Balanced" weights: rare families get larger weights in the loss
    train_counts = np.bincount(y_train, minlength=len(selected_families))
    class_weights = len(y_train) / (len(selected_families) * train_counts)
    np.save(os.path.join(output_dir, "class_weights.npy"), class_weights.astype(np.float32))

    dataset_info = {
        "families": selected_families,
        "num_features": num_features,
        "train_counts": count_per_family(y_train),
        "val_counts": count_per_family(y_val),
        "test_counts": count_per_family(y_test),
        "train_dates": [str(train_dates.min()), str(validation_start_date)],
        "test_dates": [str(test_dates.min()), str(test_dates.max())],
        "class_weights": {name: round(float(w), 4) for name, w in zip(selected_families, class_weights)},
    }
    with open(os.path.join(output_dir, "dataset_info.json"), "w") as info_file:
        json.dump(dataset_info, info_file, indent=2)

    print(json.dumps(dataset_info, indent=2))
    print("Done. Files are in", output_dir)
