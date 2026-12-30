"""Offline routing on the bundled OpenStreetMap road network."""
import gzip
import json
from functools import lru_cache
from itertools import pairwise

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from utils.config import ROAD_FILE

MAX_SNAP_KM = 0.4
DEFAULT_SPEED = 25
# Assumed free-flow speeds (km/h) for an emergency vehicle.
SPEED = {"trunk": 60, "primary": 50, "secondary": 45, "tertiary": 38, "unclassified": 30,
         "residential": 25, "living_street": 15}
MAJOR = {"trunk", "primary", "secondary"}


class OutOfAreaError(ValueError):
    pass


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(12742 * np.arcsin(np.sqrt(a)))


class RoadNetwork:
    def __init__(self, path=ROAD_FILE):
        with gzip.open(path, "rt", encoding="utf8") as f:
            raw = json.load(f)
        pos = {int(k): v for k, v in raw["nodes"].items()}
        g = nx.DiGraph()
        for way in raw["ways"]:
            kind = (way["h"] or "").removesuffix("_link")
            forward = way["o"] != "-1"
            backward = way["o"] not in ("yes", "true", "1") and way["j"] != "roundabout"
            for a, b in pairwise(way["n"]):
                km = haversine_km(*pos[a], *pos[b])
                attrs = {"km": km, "free_min": km / SPEED.get(kind, DEFAULT_SPEED) * 60,
                         "major": kind in MAJOR}
                if forward:
                    g.add_edge(a, b, **attrs)
                if backward:
                    g.add_edge(b, a, **attrs)
        # Keep only the part where every point can reach every other point.
        self.g = g.subgraph(max(nx.strongly_connected_components(g), key=len)).copy()
        self.pos = pos
        self.ids = list(self.g.nodes)
        self._scale = np.array([110.57, 111.32 * np.cos(np.radians(16.52))])
        self._tree = cKDTree(np.array([pos[n] for n in self.ids]) * self._scale)

    def nearest(self, lat, lon):
        km, i = self._tree.query(np.array([lat, lon]) * self._scale)
        if km > MAX_SNAP_KM:
            raise OutOfAreaError(
                f"This location is {km:.1f} km from the nearest road. "
                "Pick a point near a road in the Vijayawada area.")
        return self.ids[i]

    @staticmethod
    def _weight(traffic):
        slow = {True: 1 / (1 - 0.65 * traffic / 100), False: 1 / (1 - 0.35 * traffic / 100)}
        return lambda a, b, d: d["free_min"] * slow[d["major"]]

    def _result(self, nodes, minutes):
        return {"coords": [tuple(self.pos[n]) for n in nodes], "minutes": minutes,
                "km": sum(self.g[a][b]["km"] for a, b in pairwise(nodes))}

    def minutes_to(self, target, traffic):
        """Travel minutes from every node to `target`."""
        w = self._weight(traffic)
        return nx.single_source_dijkstra_path_length(
            self.g.reverse(copy=False), target, weight=lambda a, b, d: w(b, a, d))

    def minutes_from(self, source, traffic):
        return nx.single_source_dijkstra_path_length(self.g, source, weight=self._weight(traffic))

    def route(self, source, target, traffic):
        minutes, nodes = nx.single_source_dijkstra(
            self.g, source, target, weight=self._weight(traffic))
        return self._result(nodes, minutes)


@lru_cache(maxsize=1)
def get_network():
    return RoadNetwork()
