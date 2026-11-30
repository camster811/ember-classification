"""
LightGBM tree baseline on the prepared 10-family split.

Settings start from EMBER2024's own family config (examples/lgbm_config_family.json),
with class weights and early stopping on the validation set.
Run:  python -m training.train_lightgbm_baseline
"""
import os
import time
import numpy as np
import lightgbm as lgb
from shared.evaluate import evaluate, data_dir, results_dir

num_classes = 10
max_boosting_rounds = 1000
early_stopping_rounds = 25

# EMBER2024's family-classification settings (is_unbalance dropped: it only applies
# to binary problems; class weights are passed as sample weights instead)
lightgbm_params = {
    "objective": "multiclass",
    "num_class": num_classes,
    "metric": "multi_logloss",
    "boosting": "gbdt",
    "learning_rate": 0.1,
    "num_leaves": 64,
    "max_depth": -1,
    "min_data_in_leaf": 10,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "feature_fraction": 0.9,
    "lambda_l2": 1.0,
    "seed": 0,
    "num_threads": 0,       # 0 = use all CPU cores
    "verbosity": -1,
}


def load_split(split_name):
    features = np.load(os.path.join(data_dir, f"X_{split_name}.npy"))
    labels = np.load(os.path.join(data_dir, f"y_{split_name}.npy"))
    return features, labels


if __name__ == "__main__":
    os.makedirs(results_dir, exist_ok=True)
    class_weights = np.load(os.path.join(data_dir, "class_weights.npy"))

    # ---- Build LightGBM datasets (training samples weighted by their family's class weight) ----
    print("Loading training and validation data...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    train_set = lgb.Dataset(X_train, label=y_train, weight=class_weights[y_train])
    val_set = lgb.Dataset(X_val, label=y_val, reference=train_set)

    # ---- Train with early stopping on validation loss ----
    print("Training (progress every 25 rounds)...")
    start_time = time.time()
    model = lgb.train(
        lightgbm_params, train_set,
        num_boost_round=max_boosting_rounds,
        valid_sets=[val_set], valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stopping_rounds), lgb.log_evaluation(25)],
    )
    train_seconds = time.time() - start_time
    print(f"Training took {train_seconds / 60:.1f} min, best round {model.best_iteration}")

    model_path = os.path.join(results_dir, "lightgbm_baseline_model.txt")
    model.save_model(model_path)
    del X_train, train_set   # free memory before loading the test set

    extra_info = {
        "train_seconds": round(train_seconds, 1),
        "best_iteration": model.best_iteration,
        "hyperparameters": lightgbm_params,
    }

    # ---- Evaluate on validation, then test ----
    for split_name in ["val", "test"]:
        if split_name == "val":
            X_eval, y_eval = X_val, y_val
        else:
            del X_val
            X_eval, y_eval = load_split("test")

        start_time = time.time()
        probabilities = model.predict(X_eval, num_iteration=model.best_iteration)
        inference_seconds = time.time() - start_time
        predictions = probabilities.argmax(axis=1)

        evaluate(y_eval, predictions, "lightgbm_baseline", split_name,
                 extra_info={**extra_info,
                             "inference_seconds": round(inference_seconds, 2),
                             "inference_ms_per_sample": round(1000 * inference_seconds / len(y_eval), 4)})

    print(f"\nModel saved to {model_path}")
