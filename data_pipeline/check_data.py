import os
import numpy as np
import polars as pl

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(repo_root, "data")
num_features = 2568  # EMBER2024 feature vector length

def open_features(subset):
    # Memory-map instead of loading: data stays on disk, rows load only when used
    X = np.memmap(os.path.join(data_dir, f"X_{subset}.dat"), dtype=np.float32, mode="r")
    X = X.reshape(-1, num_features)
    y = np.memmap(os.path.join(data_dir, f"y_{subset}.dat"), dtype=np.int32, mode="r")
    return X, y

X_train, y_train = open_features("train")
X_test, y_test = open_features("test")
train_meta = pl.read_parquet(os.path.join(data_dir, "train_metadata.parquet"))
test_meta = pl.read_parquet(os.path.join(data_dir, "test_metadata.parquet"))

print("X_train:", X_train.shape, " X_test:", X_test.shape)
print("Labels match X rows:", len(y_train) == len(X_train), len(y_test) == len(X_test))
print("Metadata matches X rows:", len(train_meta) == len(X_train), len(test_meta) == len(X_test))
print("Train samples with a family label:", np.sum(y_train >= 0))  # benign/unlabeled = -1

# Top 15 families by training count (this list feeds Step 2)
print(train_meta.filter(pl.col("family").is_not_null())["family"]
      .value_counts().sort("count", descending=True).head(15))
