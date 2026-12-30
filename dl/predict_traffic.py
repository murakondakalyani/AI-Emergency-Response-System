from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np

from dl.features import SEQ_LEN, context, typical_congestion
from utils.config import TRAFFIC_MODEL


@lru_cache(maxsize=1)
def load():
    with np.load(TRAFFIC_MODEL) as saved:
        return {k: saved[k] for k in saved.files}


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def forecast(history, target):
    """The trained LSTM and its two-layer head, written out in NumPy."""
    w = load()
    h = c = np.zeros(w["lstm.weight_hh_l0"].shape[1])
    for x in np.asarray(history):
        gates = (w["lstm.weight_ih_l0"] @ x + w["lstm.bias_ih_l0"]
                 + w["lstm.weight_hh_l0"] @ h + w["lstm.bias_hh_l0"])
        i, f, g, o = np.split(gates, 4)
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
        h = _sigmoid(o) * np.tanh(c)
    hidden = np.maximum(w["head.0.weight"] @ np.concatenate([h, target]) + w["head.0.bias"], 0)
    return float((w["head.2.weight"] @ hidden + w["head.2.bias"])[0])


def predict_traffic(when: datetime, rain=False) -> int:
    """Congestion 0-100 for the given time.

    There is no live sensor feed, so the previous 6 hours are filled with the
    typical pattern. Replace `history` with real readings if you have them.
    """
    history = []
    for back in range(SEQ_LEN, 0, -1):
        t = when - timedelta(hours=back)
        weekend = t.weekday() >= 5
        history.append([typical_congestion(t.hour, weekend, rain) / 100,
                        *context(t.hour, weekend, rain)])
    value = forecast(history, context(when.hour, when.weekday() >= 5, rain))
    return int(round(min(max(value * 100, 0), 100)))


def metrics():
    w = load()
    return {"mae": float(w["mae"]), "baseline_mae": float(w["baseline_mae"])}
