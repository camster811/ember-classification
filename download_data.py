import os
import thrember

data_dir = os.path.expanduser("~/ML_FinalProject/ember-venv/data")

# Win32 only, train and test splits
thrember.download_dataset(data_dir, split="train", file_type="Win32")
thrember.download_dataset(data_dir, split="test", file_type="Win32")

# Not used in the project, but the vectorizer errors without it
thrember.download_dataset(data_dir, split="challenge")
