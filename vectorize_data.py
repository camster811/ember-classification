import os
import thrember

if __name__ == "__main__":
    data_dir = os.path.expanduser("~/ML_FinalProject/ember-venv/data")
    # Writes X_train.dat, y_train.dat, X_test.dat, y_test.dat (+ challenge)
    thrember.create_vectorized_features(data_dir, label_type="family")
