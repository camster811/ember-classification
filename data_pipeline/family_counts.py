import os
import polars as pl

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(repo_root, "data")
pl.Config.set_tbl_rows(30)  # show every row instead of "…"

train_meta = pl.read_parquet(os.path.join(data_dir, "train_metadata.parquet"))
test_meta = pl.read_parquet(os.path.join(data_dir, "test_metadata.parquet"))

# Confirm everything is Win32
print(train_meta["file_type"].value_counts())
print(test_meta["file_type"].value_counts())

# Train and test counts side by side for the 20 biggest training families
train_counts = (train_meta.filter(pl.col("family").is_not_null())
                .group_by("family").len().rename({"len": "train_count"}))
test_counts = (test_meta.filter(pl.col("family").is_not_null())
               .group_by("family").len().rename({"len": "test_count"}))

family_table = (train_counts.join(test_counts, on="family", how="left")
                .fill_null(0)
                .sort("train_count", descending=True)
                .head(20))
print(family_table)
print("Top-10 train total:", family_table.head(10)["train_count"].sum())
print("Top-10 test total:", family_table.head(10)["test_count"].sum())
