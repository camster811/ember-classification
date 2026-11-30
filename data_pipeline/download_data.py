import os
import thrember

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(repo_root, "data")

# Win32 only, train and test splits
thrember.download_dataset(data_dir, split="train", file_type="Win32")
thrember.download_dataset(data_dir, split="test", file_type="Win32")

# Not used in the project, but the vectorizer errors without it
thrember.download_dataset(data_dir, split="challenge")
