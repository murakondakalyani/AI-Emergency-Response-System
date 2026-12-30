"""LSTM that forecasts the next hour's congestion (0-100) from the last 6 hours.

PyTorch is needed only for training; dl/predict_traffic.py runs the saved weights with NumPy.
"""
import torch
import torch.nn as nn

from dl.features import N_FEATURES


class TrafficLSTM(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(N_FEATURES, hidden, batch_first=True)
        # The head also sees the calendar/weather features of the target hour.
        self.head = nn.Sequential(
            nn.Linear(hidden + N_FEATURES - 1, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, history, target):
        out, _ = self.lstm(history)
        return self.head(torch.cat([out[:, -1], target], dim=1)).squeeze(1)
