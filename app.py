import os
import tempfile
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import streamlit as st
from streamlit_folium import st_folium

from agents.dispatcher import NoUnitError, dispatch, load_facilities
from dl import predict_traffic as traffic_dl
from maps.geocode import GeocodeError, geocode
from maps.routing import OutOfAreaError
from maps.view import picker_map, plan_map
from ml import predict_severity as severity_ml
from utils import store
from utils.config import CONDITIONS, EMERGENCY_TYPES, PLACES, WEATHER

st.set_page_config(page_title="AI Emergency Response", page_icon="🚨", layout="wide")
st.title("🚨 AI Emergency Response System")
st.caption("Simulation for Vijayawada. It does not contact any real service. "
           "In a real emergency, call **112**.")

IST = timezone(timedelta(hours=5, minutes=30))
PRIORITY_ICON = {"high": "🔴", "medium": "🟠", "low": "🟢"}


@st.cache_resource(show_spinner="Loading road map and facilities...")
def warm_up():
    return load_facilities()


facilities = warm_up()

if "db" not in st.session_state:
    # run.bat sets EMERGENCY_DB to keep one permanent log on this computer. Without it
    # (the public site) every visitor gets a private, temporary log.
    st.session_state["db"] = os.environ.get("EMERGENCY_DB") or str(
        Path(tempfile.mkdtemp(prefix="emergency_")) / "incidents.db")
db = st.session_state["db"]


def choose_location():
    """Return (lat, lon, label), or None while no location is set."""
    mode = st.sidebar.radio("Location", ["Landmark", "Address search", "Click on map"])
    if mode == "Landmark":
        place = st.sidebar.selectbox("Select landmark", list(PLACES))
        return *PLACES[place], place
    if mode == "Address search":
        text = st.sidebar.text_input("Address or place in Vijayawada").strip()
        if not text:
            st.sidebar.info("Type an address and press Enter.")
            return None
        try:
            hit = geocode(text)
        except GeocodeError as exc:
            st.sidebar.error(str(exc))
            return None
        if not hit:
            st.sidebar.warning("Address not found in the Vijayawada area. Try another name.")
            return None
        st.sidebar.success(hit[2])
        return hit[0], hit[1], text
    point = st.session_state.get("clicked")
    if not point:
        st.sidebar.info("Click the emergency location on the map.")
        return None
    return *point, f"Map point {point[0]:.4f}, {point[1]:.4f}"


def show_plan(plan, incident_id):
    st.subheader(f"Incident #{incident_id}: {plan['vehicle']} dispatched")
    if plan["note"]:
        st.warning(plan["note"])
    cols = st.columns(4)
    cols[0].metric("Arrives in", f"{plan['eta']:.0f} min")
    cols[1].metric("Priority", f"{PRIORITY_ICON[plan['priority']]} {plan['priority'].title()}")
    cols[2].metric("Severity", f"{plan['severity']} / 100")
    cols[3].metric("Traffic", f"{plan['traffic']} / 100")
    st.write(f"**From:** {plan['base']['name']} ({plan['to_scene']['km']:.1f} km)")
    if plan["hospital"]:
        st.write(f"**Then to:** {plan['hospital']['name']} ({plan['to_hospital']['km']:.1f} km, "
                 f"{plan['to_hospital']['minutes']:.0f} min)")
    st.iframe(plan_map(plan).get_root().render(), height=520)
    if plan["alternatives"]:
        with st.expander("Next closest units"):
            st.dataframe(plan["alternatives"], hide_index=True)


st.sidebar.header("Emergency request")
location = choose_location()
emergency = st.sidebar.selectbox("Emergency type", EMERGENCY_TYPES, format_func=str.title)
condition = st.sidebar.select_slider("Condition of people", CONDITIONS, format_func=str.title)
victims = st.sidebar.number_input("People affected", 1, 20, 1)
vulnerable = st.sidebar.checkbox("Child, elderly or pregnant person involved")
hazard = st.sidebar.checkbox("Ongoing danger (fire spreading, weapon, trapped)")
weather = st.sidebar.selectbox("Weather", WEATHER, format_func=str.title)
when = datetime.now(IST).replace(tzinfo=None)  # hosting servers run on UTC
if not st.sidebar.toggle("Use current time", True):
    when = datetime.combine(st.sidebar.date_input("Date", when.date()),
                            st.sidebar.time_input("Time", time(18, 0)))

if st.sidebar.button("🔴 Request help", type="primary", width="stretch", disabled=location is None):
    st.session_state.pop("result", None)
    try:
        plan = dispatch(location[0], location[1], emergency, condition, victims, vulnerable,
                        hazard, when, weather == "rain", store.busy_units(db))
        st.session_state["result"] = (plan, store.add(plan, location[2], db))
    except (OutOfAreaError, NoUnitError) as exc:
        st.error(str(exc))

tab_dispatch, tab_log, tab_models = st.tabs(["Dispatch", "Incidents", "Models"])

with tab_dispatch:
    if "result" in st.session_state:
        if st.button("New request"):
            del st.session_state["result"]
            st.rerun()
        show_plan(*st.session_state["result"])
    else:
        lat, lon = location[:2] if location else PLACES["Benz Circle"]
        st.write("Fill in the request on the left, then press **Request help**.  \n"
                 "🔴 Emergency  🟢 Hospital  🟠 Fire station  🔵 Police")
        event = st_folium(picker_map(lat, lon, facilities), height=520, use_container_width=True,
                          returned_objects=["last_clicked"], key="picker")
        click = (event or {}).get("last_clicked")
        if click and st.session_state.get("clicked") != (click["lat"], click["lng"]):
            st.session_state["clicked"] = (click["lat"], click["lng"])
            st.rerun()

with tab_log:
    log = store.all_incidents(db)
    active = log[log["status"] == "active"]
    cols = st.columns(3)
    cols[0].metric("Total", len(log))
    cols[1].metric("Active", len(active))
    cols[2].metric("Average arrival", f"{log['eta'].mean():.1f} min" if len(log) else "-")
    if log.empty:
        st.info("No incidents yet.")
    else:
        if len(active):
            labels = {r.id: f"#{r.id} {r.vehicle}, {r.place}" for r in active.itertuples()}
            chosen = st.selectbox("Active incident", list(labels), format_func=labels.get)
            if st.button("Close incident and free the unit"):
                store.close(chosen, db)
                st.rerun()
        st.dataframe(log.drop(columns=["lat", "lon", "unit_type"]), hide_index=True)
        st.download_button("Download CSV", log.to_csv(index=False).encode("utf-8-sig"),
                           "incidents.csv", "text/csv")

with tab_models:
    st.info("Both models are trained on simulated data, so these scores show how well they learned "
            "the simulation, not real-world accuracy.")
    left, right = st.columns(2)
    with left:
        m = traffic_dl.metrics()
        st.subheader("Traffic forecast (LSTM)")
        st.metric("Average error", f"{m['mae']:.1f} points",
                  help=f"Repeating the last hour's value gives {m['baseline_mae']:.1f}.")
        st.caption(f"Forecast for {when:%d %b %Y}, by hour")
        st.line_chart([traffic_dl.predict_traffic(when.replace(hour=h), weather == "rain")
                       for h in range(24)], x_label="Hour", y_label="Congestion")
    with right:
        m = severity_ml.metrics()
        st.subheader("Severity (Random Forest)")
        st.metric("Average error", f"{m['mae']:.1f} points", help=f"R² {m['r2']:.2f}")
        st.caption("What the model relies on most")
        st.bar_chart(severity_ml.importances(), horizontal=True)
