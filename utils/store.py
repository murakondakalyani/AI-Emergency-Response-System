"""Incident log in SQLite. Open incidents keep their unit busy.

`db` is the database file; app.py decides whether it is shared or private to one visitor.
"""
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))

SCHEMA = """CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, place TEXT, lat REAL, lon REAL,
    emergency TEXT, condition TEXT, victims INTEGER, traffic INTEGER, severity INTEGER,
    priority TEXT, vehicle TEXT, unit_type TEXT, base TEXT, hospital TEXT, eta REAL,
    status TEXT DEFAULT 'active', closed TEXT)"""


def _connect(db):
    con = sqlite3.connect(db)
    con.execute(SCHEMA)
    return con


def add(plan, place, db):
    row = {k: plan[k] for k in ("lat", "lon", "emergency", "condition", "victims", "traffic",
                                "severity", "priority", "vehicle", "unit_type")}
    row |= {"created": datetime.now(IST).replace(tzinfo=None).isoformat(" ", "seconds"), "place": place,
            "base": plan["base"]["name"], "eta": round(plan["eta"], 1),
            "hospital": plan["hospital"]["name"] if plan["hospital"] else None}
    with closing(_connect(db)) as con, con:
        cur = con.execute(f"INSERT INTO incidents ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                          list(row.values()))
        return cur.lastrowid


def close(incident_id, db):
    with closing(_connect(db)) as con, con:
        con.execute("UPDATE incidents SET status='closed', closed=? WHERE id=? AND status='active'",
                    (datetime.now(IST).replace(tzinfo=None).isoformat(" ", "seconds"), int(incident_id)))


def busy_units(db):
    with closing(_connect(db)) as con:
        return {(b, u): n for b, u, n in con.execute(
            "SELECT base, unit_type, COUNT(*) FROM incidents WHERE status='active' GROUP BY base, unit_type")}


def all_incidents(db):
    with closing(_connect(db)) as con:
        return pd.read_sql_query("SELECT * FROM incidents ORDER BY id DESC", con)
