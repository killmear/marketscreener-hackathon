"""Local first-observation journal for DS windows and offline CSV reconciliation."""
import argparse
import csv
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from src.common import COLS, MIN


def observe(path, window, now):
    """Check all overlapping timestamps, even when the prediction would be a duplicate."""
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS ds_first(
            symbol TEXT, t INTEGER, seen_ms INTEGER, rd REAL, o REAL, h REAL, l REAL,
            c REAL, v REAL, PRIMARY KEY(symbol,t))""")
        rows = db.execute(
            "SELECT t,rd,o,h,l,c,v FROM ds_first WHERE symbol=? AND t BETWEEN ? AND ?",
            (window.symbol, window.timestamps[0], window.timestamps[-1]))
        old = {r[0]: r[1:] for r in rows}
        rd, prices = False, False
        for t, values in zip(window.timestamps, window.features):
            if t in old:
                rd |= values[0] != old[t][0]
                prices |= tuple(values[1:]) != old[t][1:]
        if rd or prices:
            if rd and prices:
                return "RD_OHLCV_CHANGED"
            return "RD_CHANGED" if rd else "OHLCV_CHANGED"
        db.executemany("INSERT INTO ds_first VALUES (?,?,?,?,?,?,?,?,?)",
                       [(window.symbol, t, now, *values)
                        for t, values in zip(window.timestamps, window.features) if t not in old])
        db.execute("DELETE FROM ds_first WHERE symbol=? AND t<=?",
                   (window.symbol, window.timestamps[-1] - 65 * 1440 * MIN))


def compare(database, archive):
    counts = dict(matched=0, missing_in_journal=0, rd_changed=0, ohlcv_changed=0)
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)) as db, \
            open(archive, encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if not {"symbol", "timestamp", *COLS}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must include symbol, timestamp, RD and OHLCV")
        seen = set()
        for row in reader:
            key = row["symbol"], int(row["timestamp"])
            if key in seen:
                raise ValueError("duplicate symbol and timestamp")
            seen.add(key)
            values = tuple(float(row[k]) for k in COLS)
            if not all(map(math.isfinite, values)):
                raise ValueError("nonfinite value")
            first = db.execute("SELECT rd,o,h,l,c,v FROM ds_first WHERE symbol=? AND t=?", key).fetchone()
            if first is None:
                counts["missing_in_journal"] += 1
                continue
            counts["matched"] += 1
            counts["rd_changed"] += first[0] != values[0]
            counts["ohlcv_changed"] += first[1:] != values[1:]
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("database")
    parser.add_argument("archive")
    args = parser.parse_args()
    print(json.dumps(compare(args.database, args.archive)))
