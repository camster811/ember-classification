"""
CNN for 10-family malware classification on the prepared EMBER2024 split.

The 256-value byte-entropy histogram (columns 263-518) is reshaped into a 16x16 grid
(entropy bins x byte-value bins) and passed through convolutions, which can pick up local
patterns typical of packed, encrypted or code-heavy regions. A dense branch handles the
other 2,312 features, and the two branches are joined before the classifier.

Runs (same as the other models):
  python -m training.train_cnn --overfit        # sanity check on 1,000 training samples
  python -m training.train_cnn                  # full training run, scored on validation only
  python -m shared.tune --model cnn           # 12-trial search
  python -m shared.tune --model cnn --final   # 3-seed final runs with test
Ablation (no dense branch): training/ablations/train_cnn_nodense.py
"""
import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from shared.evaluate import evaluate, data_dir, results_dir
from training.train_mlp import get_device, load_split, predict, train_one_epoch

# Default hyperparameters (tune.py varies filters, kernel_size, learning_rate, dropout, weight_decay)
default_config = {
    "learning_rate": 3e-4,
    "filters": 64,
    "kernel_size": 3,
    "dropout": 0.2,
    "weight_decay": 1e-4,
    "use_dense_branch": True,   # set False for the "CNN only" ablation
    "batch_size": 512,
    "max_epochs": 30,
    "early_stopping_patience": 5,
}
num_classes = 10
entropy_start, entropy_end = 263, 519   # byte-entropy histogram columns
num_features = 2568
num_other_features = num_features - (entropy_end - entropy_start)   # 2,312
conv_output_size = 128
dense_output_size = 256


class EntropyCNN(nn.Module):
    def __init__(self, filters, kernel_size, dropout, use_dense_branch):
        super().__init__()
        padding = kernel_size // 2   # keeps the grid size the same through each convolution
        self.use_dense_branch = use_dense_branch

        # Convolution branch: 16x16 -> 8x8 -> 4x4, then flattened to a vector
        self.conv_branch = nn.Sequential(
            nn.Conv2d(1, filters, kernel_size, padding=padding), nn.ReLU(),
            nn.Conv2d(filters, filters, kernel_size, padding=padding), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(filters, 2 * filters, kernel_size, padding=padding), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(2 * filters * 4 * 4, conv_output_size), nn.ReLU(), nn.Dropout(dropout),
        )

        # Dense branch for every feature that isn't the entropy histogram
        if use_dense_branch:
            self.dense_branch = nn.Sequential(
                nn.Linear(num_other_features, dense_output_size), nn.ReLU(), nn.Dropout(dropout))
            joined_size = conv_output_size + dense_output_size
        else:
            joined_size = conv_output_size

        self.classifier = nn.Sequential(
            nn.Linear(joined_size, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes))

    def forward(self, features):
        entropy_grid = features[:, entropy_start:entropy_end].reshape(-1, 1, 16, 16)
        joined = self.conv_branch(entropy_grid)
        if self.use_dense_branch:
            other_features = torch.cat([features[:, :entropy_start], features[:, entropy_end:]], dim=1)
            joined = torch.cat([joined, self.dense_branch(other_features)], dim=1)
        return self.classifier(joined)


def build_model(config):
    return EntropyCNN(config["filters"], config["kernel_size"], config["dropout"],
                      config.get("use_dense_branch", True))


def train_model(config, X_train, y_train, X_val, y_val, class_weights, device, seed):
    """Same training loop as the MLP and Transformer: Adam, class-weighted loss, early stopping on val macro-F1."""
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
    optimizer = torch.optim.Adam(model.parameters(), lr=default_config["learning_rate"])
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
    print("Loading data...")
    X_train, y_train = load_split("train", device)
    X_val, y_val = load_split("val", device)
    class_weights = torch.from_numpy(np.load(os.path.join(data_dir, "class_weights.npy"))).to(device)

    start_time = time.time()
    model, history, best_epoch = train_model(config, X_train, y_train, X_val, y_val,
                                             class_weights, device, args.seed)
    train_seconds = time.time() - start_time

    os.makedirs(results_dir, exist_ok=True)
    model_name = f"cnn_seed{args.seed}"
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
