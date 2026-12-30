import pandas as pd

from utils.config import CONDITIONS, EMERGENCY_TYPES

FEATURES = ["is_medical", "is_fire", "is_police", "condition", "victims",
            "vulnerable", "hazard", "traffic"]


def make_row(emergency, condition, victims, vulnerable, hazard, traffic):
    if emergency not in EMERGENCY_TYPES:
        raise ValueError(f"Unknown emergency type: {emergency}")
    return {"is_medical": int(emergency == "medical"), "is_fire": int(emergency == "fire"),
            "is_police": int(emergency == "police"), "condition": CONDITIONS.index(condition),
            "victims": int(victims), "vulnerable": int(vulnerable), "hazard": int(hazard),
            "traffic": int(traffic)}


def to_frame(rows):
    return pd.DataFrame(rows)[FEATURES]
