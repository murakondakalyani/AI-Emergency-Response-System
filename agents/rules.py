"""Priority rules (thresholds from the original knowledge/rules.pl)."""


def priority(severity, condition):
    # A critical patient is always high priority, even if the model scores low.
    if severity > 80 or condition == "critical":
        return "high"
    return "medium" if severity > 50 else "low"


def required_unit(emergency, prio):
    """Return (fleet column, display label)."""
    if emergency == "medical":
        return ("icu_ambulances", "🚑 ICU Ambulance") if prio == "high" else ("ambulances", "🚑 Ambulance")
    if emergency == "fire":
        return "fire_trucks", "🚒 Fire Truck"
    if emergency == "police":
        return "police_vehicles", "🚓 Police Vehicle"
    raise ValueError(f"Unknown emergency type: {emergency}")
