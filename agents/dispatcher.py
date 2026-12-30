"""Dispatch agent: scores an incident, picks the fastest free unit and routes it."""
from datetime import datetime
from functools import lru_cache

import pandas as pd

from agents.rules import priority, required_unit
from dl.predict_traffic import predict_traffic
from maps.routing import OutOfAreaError, get_network
from ml.predict_severity import predict_severity
from utils.config import FACILITY_FILE

TURNOUT_MIN = 1.5  # assumed time for the crew to leave the station


class NoUnitError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_facilities():
    """Facilities that sit on the road network, with their nearest road node."""
    net, rows = get_network(), []
    for row in pd.read_csv(FACILITY_FILE).to_dict("records"):
        try:
            rows.append({**row, "node": net.nearest(row["lat"], row["lon"])})
        except OutOfAreaError:
            continue
    return rows


def dispatch(lat, lon, emergency, condition="stable", victims=1, vulnerable=False,
             hazard=False, when=None, rain=False, busy=None):
    """Build a dispatch plan. `busy` maps (facility name, fleet column) to units in use."""
    busy = busy or {}
    net = get_network()
    scene = net.nearest(lat, lon)
    traffic = predict_traffic(when or datetime.now(), rain)
    severity = predict_severity(emergency, condition, victims, vulnerable, hazard, traffic)
    prio = priority(severity, condition)
    column, label = required_unit(emergency, prio)

    times = net.minutes_to(scene, traffic)

    def pick(col):
        free = [f for f in load_facilities() if f[col] > busy.get((f["name"], col), 0)]
        return sorted(free, key=lambda f: times[f["node"]])

    ranked, note = pick(column), None
    if not ranked and emergency == "medical":
        # Any ambulance beats none.
        wanted = label
        column, label = (("ambulances", "🚑 Ambulance") if column == "icu_ambulances"
                         else ("icu_ambulances", "🚑 ICU Ambulance"))
        ranked, note = pick(column), f"No free {wanted}; sending {label} instead."
    if not ranked:
        raise NoUnitError(f"No free {label} is available. Close a finished incident to free one.")

    base = ranked[0]
    to_scene = net.route(base["node"], scene, traffic)
    plan = {
        "lat": lat, "lon": lon, "emergency": emergency, "condition": condition,
        "victims": victims, "traffic": traffic, "severity": severity, "priority": prio,
        "vehicle": label, "unit_type": column, "base": base, "to_scene": to_scene,
        "eta": TURNOUT_MIN + to_scene["minutes"], "note": note,
        "alternatives": [{"Base": f["name"], "ETA (min)": round(TURNOUT_MIN + times[f["node"]], 1)}
                         for f in ranked[1:4]],
        "hospital": None, "to_hospital": None,
    }
    if emergency == "medical":
        out = net.minutes_from(scene, traffic)
        plan["hospital"] = min((f for f in load_facilities() if f["type"] == "hospital"),
                               key=lambda f: out[f["node"]])
        plan["to_hospital"] = net.route(scene, plan["hospital"]["node"], traffic)
    return plan
