"""Generate training data and fit the severity model.

Run from the project folder:  python -m ml.train_severity

The data is synthetic: the scoring formula below is an assumption, not medical
guidance. To use real cases, replace data/severity_training.csv and run with
--use-csv.
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from ml.features import FEATURES, make_row, to_frame
from utils.config import CONDITIONS, EMERGENCY_TYPES, SEVERITY_DATA, SEVERITY_MODEL


def generate(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    rows, scores = [], []
    base = {"medical": 20, "fire": 28, "police": 15}
    for _ in range(n):
        emergency = str(rng.choice(EMERGENCY_TYPES))
        condition = int(rng.integers(3))
        victims = int(np.clip(rng.geometric(0.35), 1, 20))
        vulnerable, hazard = int(rng.random() < 0.3), int(rng.random() < 0.3)
        traffic = int(rng.integers(0, 101))
        score = (base[emergency] + [0, 22, 48][condition] + 12 * np.log2(victims) * 0.6
                 + 7 * vulnerable + 12 * hazard + 0.06 * traffic + rng.normal(0, 4))
        rows.append(make_row(emergency, CONDITIONS[condition], victims, vulnerable, hazard, traffic))
        scores.append(round(float(np.clip(score, 0, 100)), 1))
    return to_frame(rows).assign(severity=scores)


def main():
    if "--use-csv" in sys.argv:
        data = pd.read_csv(SEVERITY_DATA)
    else:
        data = generate()
        data.to_csv(SEVERITY_DATA, index=False)
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data["severity"], test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"mae": float(mean_absolute_error(y_test, pred)),
               "r2": float(r2_score(y_test, pred)), "test_rows": len(y_test)}
    SEVERITY_MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "metrics": metrics}, SEVERITY_MODEL, compress=3)
    print(f"Severity model trained. Test MAE {metrics['mae']:.1f}, R2 {metrics['r2']:.2f}")


if __name__ == "__main__":
    main()
