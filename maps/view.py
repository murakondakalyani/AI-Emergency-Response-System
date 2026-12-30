"""Folium maps for the app."""
import json
from html import escape

import folium
from jinja2 import Template

ICONS = {"hospital": ("green", "plus"), "fire_station": ("orange", "fire"), "police": ("blue", "star")}
DOT = {"hospital": "#2ca02c", "fire_station": "#ff7f0e", "police": "#1f77b4"}


class MovingUnit(folium.MacroElement):
    """Animates one emoji marker along a list of points in the browser."""
    _template = Template("""
        {% macro script(this, kwargs) %}
        (function () {
            var pts = {{ this.points }}, total = {{ this.seconds }} * 1000, start = null;
            var unit = L.marker(pts[0], {zIndexOffset: 1000, icon: L.divIcon({
                html: '<div style="font-size:30px;line-height:30px">{{ this.emoji }}</div>',
                className: '', iconSize: [30, 30], iconAnchor: [15, 15]})})
                .addTo({{ this._parent.get_name() }});
            function step(now) {
                if (start === null) start = now;
                var p = Math.min((now - start) / total, 1) * (pts.length - 1);
                var i = Math.min(Math.floor(p), pts.length - 2), f = p - i;
                unit.setLatLng([pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f,
                                pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f]);
                if (p < pts.length - 1) requestAnimationFrame(step);
            }
            requestAnimationFrame(step);
        })();
        {% endmacro %}""")

    def __init__(self, points, emoji, seconds):
        super().__init__()
        self._name = "MovingUnit"
        self.points, self.emoji, self.seconds = json.dumps(points), emoji, seconds


def _marker(m, lat, lon, text, color, icon):
    folium.Marker([lat, lon], tooltip=escape(text), icon=folium.Icon(color=color, icon=icon)).add_to(m)


def picker_map(lat, lon, facilities):
    # Circles need no image files, which streamlit-folium does not always load.
    m = folium.Map(location=[lat, lon], zoom_start=13)
    for f in facilities:
        folium.CircleMarker([f["lat"], f["lon"]], radius=7, color="white", weight=2, fill=True,
                            fill_color=DOT[f["type"]], fill_opacity=1,
                            tooltip=escape(f["name"])).add_to(m)
    folium.CircleMarker([lat, lon], radius=12, color="#d62728", weight=4, fill=True,
                        fill_opacity=0.35, tooltip="Emergency location").add_to(m)
    return m


def plan_map(plan):
    base, scene = plan["base"], [plan["lat"], plan["lon"]]
    first = [[base["lat"], base["lon"]], *map(list, plan["to_scene"]["coords"]), scene]
    path, m = first, folium.Map(location=scene, zoom_start=14)
    folium.PolyLine(first, color="#d62728", weight=6, opacity=0.8, tooltip="To the emergency").add_to(m)
    if plan["hospital"]:
        h = plan["hospital"]
        second = [scene, *map(list, plan["to_hospital"]["coords"]), [h["lat"], h["lon"]]]
        folium.PolyLine(second, color="#2ca02c", weight=5, opacity=0.8, dash_array="8",
                        tooltip="To the hospital").add_to(m)
        _marker(m, h["lat"], h["lon"], f"Hospital: {h['name']}", *ICONS["hospital"])
        path = first + second[1:]
    if not plan["hospital"] or plan["hospital"]["name"] != base["name"]:
        _marker(m, base["lat"], base["lon"], f"Unit base: {base['name']}", *ICONS[base["type"]])
    _marker(m, *scene, "Emergency location", "red", "exclamation-sign")
    MovingUnit(path, plan["vehicle"].split()[0], 14).add_to(m)
    m.fit_bounds([[min(p[0] for p in path), min(p[1] for p in path)],
                  [max(p[0] for p in path), max(p[1] for p in path)]], padding=(30, 30))
    return m
