"""Turn a typed address into coordinates with OpenStreetMap Nominatim (needs internet)."""
from functools import lru_cache

from geopy.exc import GeopyError
from geopy.geocoders import Nominatim


class GeocodeError(RuntimeError):
    pass


@lru_cache(maxsize=256)
def geocode(text):
    """Return (lat, lon, name) or None if not found."""
    try:
        hit = Nominatim(user_agent="ai-emergency-response-demo").geocode(
            text, timeout=8, country_codes="in", viewbox=[(16.75, 80.50), (16.42, 80.85)], bounded=True)
    except GeopyError as exc:
        raise GeocodeError("Address search is unavailable. Pick a landmark or click the map.") from exc
    return (hit.latitude, hit.longitude, hit.address) if hit else None
