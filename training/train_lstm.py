"""
LSTM for 10-family malware classification on the prepared EMBER2024 split.

EMBER's 12 feature groups are fed to the LSTM as an ordered sequence of 12 time steps,
following the proposal's order: header-level info -> sections -> imports/exports ->
strings -> byte statistics. Each group has a different size, so each gets its own linear
layer that projects it to a common step size first. The LSTM's final hidden state is classified.

EMBER features have no natural order, so the group order is an assumption; the
ablation wrappers (training/ablations/train_lstm_reversed.py, train_lstm_shuffled.py) test how much it matters.

Runs (same as the other models):
  python -m training.train_lstm --overfit        # sanity check on 1,000 training samples
  python -m training.train_lstm                  # full training run, scored on validation only
  python -m shared.tune --model lstm           # 12-trial search
  python -m shared.tune --model lstm --final   # 3-seed final runs with test
"""
import os
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from shared.evaluate import evaluate, data_dir, results_dir
from training.train_mlp import get_device, load_split, predict, train_one_epoch
from training.train_transformer import feature_groups   # (name, size) for all 12 groups, in column order

# Default hyperparameters (tune.py varies hidden_size, num_layers, learning_rate, dropout, weight_decay)
default_config = {
    "learning_rate": 3e-4,
    "hidden_size": 128,
    "num_layers": 1,
    "dropout": 0.2,
    "weight_decay": 1e-4,
    "group_order": "default",   # "default", "reversed" or "shuffled" (ablation)
    "batch_size": 512,
    "max_epochs": 30,
    "early_stopping_patience": 5,
}
num_classes = 10
step_size = 128   # every group is projected to this many values before entering the LSTM

# Proposal order: header-level info -> sections -> imports/exports -> strings -> byte statistics
default_group_order = [
    "general", "header", "data_directories", "rich_header", "authenticode", "pe_warnings",
    "sections",
    "imports", "exports",
    "strings",
    "byte_histogram", "byte_entropy_histogram",
]


def get_group_order(order_name):
    if order_name == "default":
        return list(default_group_order)
    if order_name == "reversed":
        return list(reversed(default_group_order))
    if order_name == "shuffled":
        shuffled = list(default_group_order)
        random.Random(0).shuffle(shuffled)   # fixed shuffle, the same every run
        return shuffled
    raise ValueError(f"Unknown group_order: {order_name}")


class FeatureGroupLSTM(nn.Module):
    def __init__(self, hidden_size, num_layers, dropout, group_order):
        super().__init__()
        # Column range of every group in the 2,568-feature vector
        column_ranges = {}
        start = 0
        for name, size in feature_groups:
            column_ranges[name] = (start, start + size)
            start += size
        self.step_ranges = [column_ranges[name] for name in group_order]

        # One projection per time step, so groups of different sizes become equal-size steps
        self.group_to_step = nn.ModuleList(nn.Linear(end - start, step_size) for start, end in self.step_ranges)
        self.lstm = nn.LSTM(step_size, hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)   # between-layer dropout needs 2+ layers
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, features):
        # (batch, 2568) -> (batch, 12 steps, step_size)
        steps = torch.stack([torch.relu(projection(features[:, start:end]))
                             for projection, (start, end) in zip(self.group_to_step, self.step_ranges)], dim=1)
        _, (final_hidden, _) = self.lstm(steps)
        return self.classifier(self.dropout(final_hidden[-1]))   # last layer's final hidden state


def build_model(config):
    return FeatureGroupLSTM(config["hidden_size"], config["num_layers"], config["dropout"],
                            get_group_order(config.get("group_order", "default")))


def train_model(config, X_train, y_train, X_val, y_val, class_weights, device, seed):
    """Same training loop as the other models: Adam, class-weighted loss, early stopping on val macro-F1."""
    torch.manual_seed(seed)
    model = build_model(config).to(device)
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
    model = build_model({**default_config, "dropout": 0.0}).to(device)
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
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    if args.overfit:
        overfit_check(device)
        raise SystemExit

    config = dict(default_config)
    print("Config:", config)
    print("Group order:", get_group_order(config["group_order"]))
    print("Loading data...")
    X_train, y_train = load_split("train", device)
    X_val, y_val = load_split("val", device)
    class_weights = torch.from_numpy(np.load(os.path.join(data_dir, "class_weights.npy"))).to(device)

    start_time = time.time()
    model, history, best_epoch = train_model(config, X_train, y_train, X_val, y_val,
                                             class_weights, device, args.seed)
    train_seconds = time.time() - start_time

    os.makedirs(results_dir, exist_ok=True)
    model_name = f"lstm_seed{args.seed}"
    torch.save(model.state_dict(), os.path.join(results_dir, f"{model_name}.pt"))

    # Validation only; the test set is used only by tune.py --final
    start_time = time.time()
    predictions = predict(model, X_val)
    inference_seconds = time.time() - start_time
    evaluate(y_val.cpu().numpy(), predictions, model_name, "val",
             extra_info={"config": config, "seed": args.seed, "device": str(device),
                         "num_parameters": sum(parameter.numel() for parameter in model.parameters()),
                         "train_seconds": round(train_seconds, 1), "best_epoch": best_epoch,
                         "history": history, "inference_seconds": round(inference_seconds, 3),
                         "inference_ms_per_sample": round(1000 * inference_seconds / len(y_val), 5)})
