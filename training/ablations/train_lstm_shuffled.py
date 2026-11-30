"""
Ablation: the LSTM with its feature groups in a fixed random order.
Reuses the tuned LSTM settings:
  python -m shared.tune --model lstm_shuffled --final --config-from lstm
"""
from training import train_lstm


def train_model(config, *args, **kwargs):
    return train_lstm.train_model({**config, "group_order": "shuffled"}, *args, **kwargs)
