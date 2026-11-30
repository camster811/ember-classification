import os
import thrember

if __name__ == "__main__":
    data_dir = os.path.expanduser("~/ML_FinalProject/ember-venv/data")
    train_meta, test_meta, _ = thrember.read_metadata(data_dir)

    # Keeps sha256, family name, first_submission_date, etc., aligned with X rows
    train_meta.write_parquet(os.path.join(data_dir, "train_metadata.parquet"))
    test_meta.write_parquet(os.path.join(data_dir, "test_metadata.parquet"))
