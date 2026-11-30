import os
import thrember

if __name__ == "__main__":
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(repo_root, "data")
    train_meta, test_meta, _ = thrember.read_metadata(data_dir)

    # Keeps sha256, family name, first_submission_date, etc., aligned with X rows
    train_meta.write_parquet(os.path.join(data_dir, "train_metadata.parquet"))
    test_meta.write_parquet(os.path.join(data_dir, "test_metadata.parquet"))
