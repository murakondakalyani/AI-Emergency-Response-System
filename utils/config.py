"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

ROAD_FILE = DATA_DIR / "road_network.json.gz"
FACILITY_FILE = DATA_DIR / "facilities.csv"
SEVERITY_DATA = DATA_DIR / "severity_training.csv"
SEVERITY_MODEL = MODEL_DIR / "severity_model.pkl"
TRAFFIC_MODEL = MODEL_DIR / "traffic_lstm.npz"

EMERGENCY_TYPES = ["medical", "fire", "police"]
CONDITIONS = ["stable", "serious", "critical"]
WEATHER = ["clear", "rain"]

# Coordinates from OpenStreetMap; all lie inside the bundled road network.
PLACES = {
    "Benz Circle": (16.49844, 80.65270),
    "Auto Nagar": (16.50180, 80.67596),
    "Vijayawada Railway Station": (16.52042, 80.61968),
    "Pandit Nehru Bus Station": (16.50878, 80.61571),
    "Kanaka Durga Temple": (16.51541, 80.60653),
    "Governorpet": (16.51249, 80.62073),
    "Patamata": (16.49488, 80.66254),
    "Kanuru": (16.48385, 80.68575),
    "Gollapudi": (16.53745, 80.58490),
    "Ajit Singh Nagar": (16.53945, 80.64050),
    "Gunadala": (16.51880, 80.65889),
    "Enikepadu": (16.51642, 80.70119),
    "Nunna": (16.57875, 80.68381),
    "Vijayawada Airport (Gannavaram)": (16.53300, 80.79949),
}
