import os
import thrember

if __name__ == "__main__":
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(repo_root, "data")
    # Writes X_train.dat, y_train.dat, X_test.dat, y_test.dat (+ challenge)
    thrember.create_vectorized_features(data_dir, label_type="family")
