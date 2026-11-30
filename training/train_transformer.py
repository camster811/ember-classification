"""
Transformer for 10-family malware classification on the prepared EMBER2024 split.

Each of EMBER's 12 feature groups (header, sections, imports, ...) becomes one token,
a learned [CLS] token is added in front, and self-attention lets every group
compare itself against every other group. The [CLS] token's output is classified.

Runs (same as the MLP):
  python -m training.train_transformer --overfit        # sanity check on 1,000 training samples
  python -m training.train_transformer                  # full training run, scored on validation only
  python -m training.train_transformer --test --seed 1  # final run (week 4): also scores the test set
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

# Default hyperparameters (the week-3 random search will vary these)
default_config = {
    "learning_rate": 3e-4,        # transformers usually need a lower rate than MLPs
    "token_size": 128,            # size of each feature-group token (must divide by num_heads)
    "num_heads": 4,
    "num_layers": 2,
    "dropout": 0.1,
    "weight_decay": 1e-4,
    "batch_size": 512,
    "max_epochs": 30,
    "early_stopping_patience": 5,
}
num_classes = 10

# EMBER2024 feature groups, in column order (sizes add up to 2,568)
feature_groups = [
    ("general", 7), ("byte_histogram", 256), ("byte_entropy_histogram", 256),
    ("strings", 177), ("header", 224), ("sections", 1282), ("imports", 129),
    ("exports", 74), ("data_directories", 34), ("rich_header", 33),
    ("authenticode", 8), ("pe_warnings", 88),
]


class FeatureGroupTransformer(nn.Module):
    def __init__(self, token_size, num_heads, num_layers, dropout):
        super().__init__()
        # Column ranges for slicing each group out of the 2,568-feature vector
        self.group_ranges = []
        start = 0
        for _, size in feature_groups:
            self.group_ranges.append((start, start + size))
            start += size

        # One linear layer per group turns that group's features into a token.
        # Because every group has its own projection, the tokens already carry their
        # group identity, so no separate position embedding is needed.
        self.group_to_token = nn.ModuleList(nn.Linear(size, token_size) for _, size in feature_groups)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, token_size))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_size, nhead=num_heads, dim_feedforward=4 * token_size,
            dropout=dropout, batch_first=True, norm_first=True)   # norm_first trains more stably
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(token_size)
        self.classifier = nn.Linear(token_size, num_classes)

    def forward(self, features):
        # (batch, 2568) -> (batch, 12 tokens, token_size)
        tokens = torch.stack([projection(features[:, start:end])
                              for projection, (start, end) in zip(self.group_to_token, self.group_ranges)], dim=1)
        # Put the [CLS] token in front -> (batch, 13, token_size)
        cls_tokens = self.cls_token.expand(len(features), -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)

        encoded = self.encoder(tokens)
        return self.classifier(self.final_norm(encoded[:, 0]))   # classify from the [CLS] output


def build_model(config):
    return FeatureGroupTransformer(config["token_size"], config["num_heads"],
                                   config["num_layers"], config["dropout"])


def train_model(config, X_train, y_train, X_val, y_val, class_weights, device, seed):
    """Same training loop as the MLP: Adam, class-weighted loss, early stopping on val macro-F1."""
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
    model_name = f"transformer_seed{args.seed}"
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
