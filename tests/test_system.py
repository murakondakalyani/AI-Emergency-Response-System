from datetime import datetime

import pandas as pd
import pytest

from agents.dispatcher import NoUnitError, dispatch, load_facilities
from agents.rules import priority
from dl.predict_traffic import predict_traffic
from maps.routing import OutOfAreaError, get_network
from ml.predict_severity import predict_severity
from utils import store
from utils.config import FACILITY_FILE, PLACES

RUSH, NIGHT = datetime(2026, 1, 7, 18), datetime(2026, 1, 7, 2)
BENZ = PLACES["Benz Circle"]


def test_traffic_varies_with_time():
    assert predict_traffic(RUSH) > predict_traffic(NIGHT) + 30


def test_severity_uses_the_incident_details():
    mild = predict_severity("medical", "stable", 1, False, False, 30)
    bad = predict_severity("medical", "critical", 4, True, True, 30)
    assert mild < 50 < 80 < bad


def test_critical_is_always_high_priority():
    assert priority(10, "critical") == "high"
    assert [priority(s, "stable") for s in (50, 51, 80, 81)] == ["low", "medium", "medium", "high"]


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("emergency", ["medical", "fire", "police"])
def test_every_landmark_gets_a_connected_route(place, emergency):
    plan = dispatch(*PLACES[place], emergency, "serious", when=RUSH)
    assert 1.5 <= plan["eta"] < 60
    assert all(plan["eta"] <= a["ETA (min)"] + 0.05 for a in plan["alternatives"])
    assert (plan["hospital"] is not None) == (emergency == "medical")


def test_route_follows_real_edges_and_matches_eta():
    net = get_network()
    a, b = net.nearest(*BENZ), net.nearest(*PLACES["Nunna"])
    route = net.route(a, b, 50)
    assert route["minutes"] == pytest.approx(net.minutes_to(b, 50)[a])
    assert route["minutes"] == pytest.approx(net.minutes_from(a, 50)[b])
    assert net.route(a, b, 90)["minutes"] > route["minutes"]


@pytest.mark.parametrize("point", [(17.385, 78.486), (16.4883, 80.6446)], ids=["Hyderabad", "river"])
def test_unreachable_points_are_rejected(point):
    with pytest.raises(OutOfAreaError):
        dispatch(*point, "medical")


def test_all_facilities_are_on_the_network():
    assert len(load_facilities()) == len(pd.read_csv(FACILITY_FILE))


def test_vehicle_types():
    assert "ICU" in dispatch(*BENZ, "medical", "critical", when=RUSH)["vehicle"]
    assert "Fire" in dispatch(*BENZ, "fire", when=RUSH)["vehicle"]
    assert "Police" in dispatch(*BENZ, "police", when=RUSH)["vehicle"]


def test_busy_units_are_skipped_then_run_out():
    first = dispatch(*BENZ, "medical", "critical", when=RUSH)["base"]["name"]
    second = dispatch(*BENZ, "medical", "critical", when=RUSH, busy={(first, "icu_ambulances"): 1})
    assert second["base"]["name"] != first
    no_icu = {(f["name"], "icu_ambulances"): 1 for f in load_facilities()}
    assert "No free" in dispatch(*BENZ, "medical", "critical", when=RUSH, busy=no_icu)["note"]
    no_fire = {(f["name"], "fire_trucks"): 3 for f in load_facilities()}
    with pytest.raises(NoUnitError):
        dispatch(*BENZ, "fire", when=RUSH, busy=no_fire)


def test_incident_log(tmp_path):
    db = tmp_path / "t.db"
    plan = dispatch(*BENZ, "police", when=RUSH)
    incident = store.add(plan, "Benz Circle", db)
    assert store.busy_units(db) == {(plan["base"]["name"], "police_vehicles"): 1}
    store.close(incident, db)
    assert store.busy_units(db) == {}
    assert store.all_incidents(db).iloc[0]["status"] == "closed"


def test_numpy_lstm_matches_pytorch():
    torch = pytest.importorskip("torch")
    from dl.predict_traffic import forecast, load
    from dl.traffic_model import TrafficLSTM
    model = TrafficLSTM()
    model.load_state_dict({k: torch.tensor(load()[k]) for k in model.state_dict()})
    hist, target = torch.rand(20, 6, 5), torch.rand(20, 4)
    with torch.no_grad():
        expected = model(hist, target).numpy()
    ours = [forecast(h, t) for h, t in zip(hist.numpy(), target.numpy())]
    assert ours == pytest.approx(expected, abs=1e-4)
