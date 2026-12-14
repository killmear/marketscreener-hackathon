"""Local-only HTTP simulation with a durable receiver inbox."""
from contextlib import closing
from pathlib import Path
import sqlite3
import time
import json
import httpx
from src.common import CFG, NAMES, MIN


class DeliveryError(Exception):
    pass


class Inbox:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS inbox (
              symbol TEXT, timeframe TEXT, end_ms INTEGER, version TEXT, payload TEXT,
              PRIMARY KEY(symbol,timeframe,end_ms,version))""")

    def get(self, key):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM inbox WHERE symbol=? AND timeframe=? AND end_ms=? AND version=?",key).fetchone()
            return json.loads(row[0]) if row else None

    def receive(self, request):
        p = json.loads(request.content)
        try:
            probs = p["probabilities"]
            if not (p["schemaVersion"]=="direction.result.v1" and p["status"]=="OK"
                    and p["timeframe"]=="1m" and p["modelVersion"]==CFG["version"]
                    and p["windowClosedAt"]==p["windowEndTimestamp"]+MIN <= p["createdAt"]
                    and p["direction"] in (-1,0,1) and p["label"]==NAMES[p["direction"]+1]
                    and set(probs)==set(NAMES) and abs(sum(probs.values())-1)<1e-6
                    and all(0<=q<=1 for q in probs.values()) and p["confidence"]==probs[p["label"]]
                    and p["processingId"] and p["symbol"] and p["lastClose"]>0):
                return httpx.Response(422)
        except (KeyError, TypeError, IndexError):
            return httpx.Response(422)
        key = (p["symbol"],p["timeframe"],p["windowEndTimestamp"],p["modelVersion"])
        with closing(sqlite3.connect(self.path)) as db, db:
            cur = db.execute("INSERT OR IGNORE INTO inbox VALUES (?,?,?,?,?)", (*key,json.dumps(p)))
            return httpx.Response(201 if cur.rowcount else 200)


def deliver(payload, handler, sleep=time.sleep):
    for attempt in range(3):
        try:
            with httpx.Client(transport=httpx.MockTransport(handler), timeout=2, trust_env=False) as client:
                response = client.post("http://mock.invalid/inbox", json=payload)
            if response.status_code in (200,201):
                return response.status_code
            if response.status_code not in (500,502,503,504):
                raise DeliveryError(str(response.status_code))
        except httpx.TransportError:
            pass
        if attempt<2:
            sleep(.05 * 2**attempt)
    raise DeliveryError("retry limit")
