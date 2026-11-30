"""
MLP for 10-family malware classification on the prepared EMBER2024 split.

Runs:
  python -m training.train_mlp --overfit        # sanity check: should reach ~100% on 1,000 training samples
  python -m training.train_mlp                  # full training run, scored on validation only
  python -m training.train_mlp --test --seed 1  # final run (week 4): also scores the test set

Uses the GPU automatically when PyTorch can see one, otherwise the CPU.
"""
import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from shared.evaluate import evaluate, data_dir, results_dir

# Default hyperparameters (the week-3 random search will vary these)
default_config = {
    "learning_rate": 1e-3,
    "num_hidden_layers": 3,
    "hidden_units": 512,
    "dropout": 0.2,
    "weight_decay": 1e-4,
    "batch_size": 512,
    "max_epochs": 30,
    "early_stopping_patience": 5,   # stop after this many epochs without a better val macro-F1
}
num_features = 2568
num_classes = 10


class MLP(nn.Module):
    """Stack of Linear -> ReLU -> Dropout blocks, then a final Linear layer giving 10 class scores."""

    def __init__(self, num_hidden_layers, hidden_units, dropout):
        super().__init__()
        layers = []
        input_size = num_features
        for _ in range(num_hidden_layers):
            layers += [nn.Linear(input_size, hidden_units), nn.ReLU(), nn.Dropout(dropout)]
            input_size = hidden_units
        layers.append(nn.Linear(input_size, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, features):
        return self.network(features)


def get_device():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True   # faster matrix math on RTX cards
        print("Using GPU:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    print("No GPU found, using CPU (much slower)")
    return torch.device("cpu")


def load_split(split_name, device):
    """Load a split and move it to the device once, so batches don't need copying every step."""
    features = torch.from_numpy(np.load(os.path.join(data_dir, f"X_{split_name}.npy")))
    labels = torch.from_numpy(np.load(os.path.join(data_dir, f"y_{split_name}.npy")))
    return features.to(device), labels.to(device)


@torch.no_grad()
def predict(model, features, batch_size=4096):
    """Predicted class for every row, computed in batches."""
    model.eval()
    predictions = []
    for start in range(0, len(features), batch_size):
        scores = model(features[start:start + batch_size])
        predictions.append(scores.argmax(dim=1))
    return torch.cat(predictions).cpu().numpy()


def train_one_epoch(model, optimizer, loss_function, X_train, y_train, batch_size):
    """One pass over the training data in a random order. Returns the average loss."""
    model.train()
    shuffled_indices = torch.randperm(len(X_train), device=X_train.device)
    total_loss = 0.0
    for start in range(0, len(X_train), batch_size):
        batch_indices = shuffled_indices[start:start + batch_size]
        optimizer.zero_grad()
        loss = loss_function(model(X_train[batch_indices]), y_train[batch_indices])
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_indices)
    return total_loss / len(X_train)


def train_model(config, X_train, y_train, X_val, y_val, class_weights, device, seed):
    """Train with early stopping on validation macro-F1. Returns the best model and its training history."""
    torch.manual_seed(seed)
    model = MLP(config["num_hidden_layers"], config["hidden_units"], config["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    y_val_numpy = y_val.cpu().numpy()

    best_macro_f1, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, config["max_epochs"] + 1):
        epoch_start = time.time()
        train_loss = train_one_epoch(model, optimizer, loss_function, X_train, y_train, config["batch_size"])
        val_macro_f1 = f1_score(y_val_numpy, predict(model, X_val), average="macro")
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_macro_f1": round(val_macro_f1, 5)})
        print(f"epoch {epoch:2d}  train loss {train_loss:.4f}  val macro-F1 {val_macro_f1:.4f}  "
              f"({time.time() - epoch_start:.1f}s)")

        if val_macro_f1 > best_macro_f1:
            best_macro_f1, best_epoch = val_macro_f1, epoch
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        elif epoch - best_epoch >= config["early_stopping_patience"]:
            print(f"Early stopping: no improvement for {config['early_stopping_patience']} epochs")
            break

    model.load_state_dict(best_state)
    print(f"Best epoch {best_epoch}, val macro-F1 {best_macro_f1:.4f}")
    return model, history, best_epoch


def overfit_check(device):
    """A working model + training loop should memorize 1,000 samples almost perfectly."""
    print("Overfit check on 1,000 training samples (no dropout, no class weights)...")
    X_small, y_small = load_split("train", torch.device("cpu"))
    X_small, y_small = X_small[:1000].to(device), y_small[:1000].to(device)

    torch.manual_seed(0)
    model = MLP(num_hidden_layers=3, hidden_units=512, dropout=0.0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.CrossEntropyLoss()
    for epoch in range(1, 101):
        loss = train_one_epoch(model, optimizer, loss_function, X_small, y_small, batch_size=128)
        if epoch % 20 == 0:
            accuracy = (predict(model, X_small) == y_small.cpu().numpy()).mean()
            print(f"epoch {epoch:3d}  loss {loss:.4f}  train accuracy {accuracy:.3f}")
    print("PASS" if accuracy > 0.98 else "Check the setup: accuracy should be close to 1.0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit", action="store_true", help="run the small sanity check only")
    parser.add_argument("--test", action="store_true", help="also score the test set (final runs only)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    if args.overfit:
        overfit_check(device)
        raise SystemExit

    config = dict(default_config)
    print("Config:", config)
    print("Loading data...")
    X_train, y_train = load_split("train", device)
    X_val, y_val = load_split("val", device)
    class_weights = torch.from_numpy(np.load(os.path.join(data_dir, "class_weights.npy"))).to(device)

    start_time = time.time()
    model, history, best_epoch = train_model(config, X_train, y_train, X_val, y_val,
                                             class_weights, device, args.seed)
    train_seconds = time.time() - start_time

    os.makedirs(results_dir, exist_ok=True)
    model_name = f"mlp_seed{args.seed}"
    torch.save(model.state_dict(), os.path.join(results_dir, f"{model_name}.pt"))

    extra_info = {
        "config": config,
        "seed": args.seed,
        "device": str(device),
        "num_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_seconds": round(train_seconds, 1),
        "best_epoch": best_epoch,
        "history": history,
    }

    splits_to_score = ["val", "test"] if args.test else ["val"]
    for split_name in splits_to_score:
        if split_name == "val":
            X_eval, y_eval = X_val, y_val
        else:
            del X_train   # free memory before loading the test set
            X_eval, y_eval = load_split("test", device)
        start_time = time.time()
        predictions = predict(model, X_eval)
        inference_seconds = time.time() - start_time
        evaluate(y_eval.cpu().numpy(), predictions, model_name, split_name,
                 extra_info={**extra_info,
                             "inference_seconds": round(inference_seconds, 3),
                             "inference_ms_per_sample": round(1000 * inference_seconds / len(y_eval), 5)})
