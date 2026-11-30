"""
Ablation: the CNN without its dense branch (entropy histogram only).
Reuses the tuned CNN settings:
  python tune.py --model cnn_nodense --final --config-from cnn
"""
import train_cnn


def train_model(config, *args, **kwargs):
    return train_cnn.train_model({**config, "use_dense_branch": False}, *args, **kwargs)
