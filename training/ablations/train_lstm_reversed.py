"""
Ablation: the LSTM with its feature groups in reverse order.
Reuses the tuned LSTM settings:
  python -m shared.tune --model lstm_reversed --final --config-from lstm
"""
from training import train_lstm


def train_model(config, *args, **kwargs):
    return train_lstm.train_model({**config, "group_order": "reversed"}, *args, **kwargs)
