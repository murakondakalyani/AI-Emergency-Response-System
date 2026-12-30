from functools import lru_cache

import joblib

from ml.features import make_row, to_frame
from utils.config import SEVERITY_MODEL


@lru_cache(maxsize=1)
def _load():
    return joblib.load(SEVERITY_MODEL)


def predict_severity(emergency, condition, victims, vulnerable, hazard, traffic) -> int:
    row = make_row(emergency, condition, victims, vulnerable, hazard, traffic)
    return int(round(min(max(_load()["model"].predict(to_frame([row]))[0], 0), 100)))


def metrics():
    return _load()["metrics"]


def importances():
    model = _load()["model"]
    return dict(zip(model.feature_names_in_, model.feature_importances_))
