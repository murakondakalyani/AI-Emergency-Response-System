"""Shared inputs for the traffic model."""
import numpy as np

SEQ_LEN = 6
N_FEATURES = 5


def typical_congestion(hour, weekend, rain):
    """Assumed daily pattern: 9am and 6pm peaks, flatter weekends, worse in rain."""
    morning = 50 * np.exp(-((hour - 9) ** 2) / 5)
    evening = 58 * np.exp(-((hour - 18) ** 2) / 7)
    midday = 28 * np.exp(-((hour - 13.5) ** 2) / 14)
    level = 10 + (morning + evening) * (0.55 if weekend else 1.0) + midday
    return float(np.clip(level + (12 if rain else 0), 0, 100))


def context(hour, weekend, rain):
    angle = 2 * np.pi * hour / 24
    return [np.sin(angle), np.cos(angle), float(weekend), float(rain)]
