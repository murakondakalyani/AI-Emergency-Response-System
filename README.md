# AI Emergency Response System

A dispatch simulator for Vijayawada. You enter an emergency; it forecasts traffic, scores
severity, picks the fastest free vehicle and shows its route on a map.

**This is a simulation. It does not contact any real service. In a real emergency, call 112.**

**Live app:** https://murakondakalyani-ai-emergency-response-system-app-u3n2lb.streamlit.app/

## Run it

Double-click `run.bat`, then open http://localhost:8501 if the browser does not open by itself.
The first run on a new computer installs the packages and needs internet.

By hand:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## How it works

| Step | Code | Method |
|---|---|---|
| Traffic (0-100) | `dl/` | PyTorch LSTM using hour, weekday, weather and the last 6 hours |
| Severity (0-100) | `ml/` | Random Forest using type, condition, people, risk factors and traffic |
| Priority | `agents/rules.py` | Above 80 high, above 50 medium; a critical condition is always high |
| Unit choice | `agents/dispatcher.py` | Free unit with the shortest travel time; ICU ambulance for high-priority medical |
| Route | `maps/routing.py` | Dijkstra on OpenStreetMap roads, slowed by traffic |
| Log | `utils/store.py` | SQLite; a unit stays busy until its incident is closed |

`run.bat` keeps one permanent incident log. On a public site, each visitor gets a private log that
disappears when their session ends. The live app needs no PyTorch; the trained LSTM runs in NumPy.

Routing works offline. Address search and the map background need internet.

## Retrain and test

    pip install -r requirements-dev.txt
    python -m ml.train_severity
    python -m dl.train_traffic
    python -m pytest

To train severity on real cases, replace `data/severity_training.csv` (same columns) and run
`python -m ml.train_severity --use-csv`.

## Limits

- Both models are trained on simulated data. Their scores do not show real-world accuracy.
- Traffic is a forecast from a typical daily pattern, not a live feed.
- Facility locations are from OpenStreetMap, but the vehicle counts in `data/facilities.csv`
  are assumed. Edit that file to match reality.
- OpenStreetMap lists only one fire station here, so fire arrival times can be long.
- Vehicle speeds and the 1.5 minute crew turnout time are assumptions.

Map data (c) OpenStreetMap contributors, ODbL 1.0.
