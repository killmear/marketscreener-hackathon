"""Durable shadow transport. Only the local mock receiver is supported."""
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
import httpx
from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse
from src.common import DATA,MIN
from src.extended.constants import TF_MINUTES
from src.extended.models import names


def key(m):
    fields=[m[k] for k in ("symbol","timeframe","windowEndTimestamp","modelVersion","kind")]
    return hashlib.sha256(json.dumps(fields,separators=(",",":")).encode()).hexdigest()


class Receiver:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS received(id TEXT PRIMARY KEY, message TEXT)")

    def accept(self,m):
        try:
            p=m["probabilities"]
            label=m["label"]
            if not (m["schemaVersion"]=="ms.result.v2" and m["status"]=="OK"
                    and m["idempotencyKey"]==key(m) and m["kind"] in ("direction","turn","decision")
                    and m["processingId"] and m["symbol"] and m["modelVersion"] and m["lastClose"]>0
                    and m["windowEndTimestamp"]+MIN*TF_MINUTES[m["timeframe"]]==m["windowClosedAt"]<=m["createdAt"]
                    and m["code"] in (-1,0,1) and label==names(m["kind"])[m["code"]+1]
                    and set(p)==set(names(m["kind"])) and all(0<=v<=1 for v in p.values())
                    and abs(sum(p.values())-1)<1e-6 and m["confidence"]==p[label]):
                return 422
        except (TypeError,KeyError,ValueError,IndexError):
            return 422
        with closing(sqlite3.connect(self.path)) as db,db:
            cur=db.execute("INSERT OR IGNORE INTO received VALUES (?,?)",(key(m),json.dumps(m)))
            return 201 if cur.rowcount else 200

    def rows(self):
        with closing(sqlite3.connect(self.path)) as db:
            return [json.loads(row[0]) for row in db.execute("SELECT message FROM received ORDER BY rowid")]


def mock_app(path=None):
    app=FastAPI(title="MarketScreener local receiver")
    receiver=Receiver(path or DATA/"receiver.sqlite")
    @app.post("/signals")
    async def accept(request:Request):
        try:
            m=await request.json()
        except ValueError:
            return JSONResponse({},400)
        return JSONResponse({},receiver.accept(m))
    @app.get("/signals")
    def results():
        return receiver.rows()
    return app


def loopback(m):
    with httpx.Client(timeout=2,trust_env=False,follow_redirects=False) as c:
        return c.post("http://127.0.0.1:8090/signals",json=m,
                      headers={"Idempotency-Key":m["idempotencyKey"]}).status_code


class Queue:
    """One writer guarded by the service lock. Persist the attempt BEFORE sending."""
    def __init__(self,path,send=None):
        self.path=Path(path)
        self.receiver=Receiver(path)
        self.send=send or self.receiver.accept
        with closing(sqlite3.connect(path)) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS outbox(id TEXT PRIMARY KEY, payload TEXT,
                        tries INTEGER DEFAULT 0, state TEXT DEFAULT 'pending', http INTEGER)""")
            db.execute("UPDATE outbox SET state='exhausted' WHERE tries>=3 AND state='pending'")

    def enqueue(self,items):
        with closing(sqlite3.connect(self.path)) as db,db:
            db.executemany("INSERT OR IGNORE INTO outbox(id,payload) VALUES (?,?)",
                           [(m["idempotencyKey"],json.dumps(m,allow_nan=False)) for m in items])

    def find(self,k):
        with closing(sqlite3.connect(self.path)) as db:
            row=db.execute("SELECT payload,state FROM outbox WHERE id=?",(k,)).fetchone()
            return (json.loads(row[0]),row[1]) if row else None

    def flush(self,sleep=time.sleep):
        with closing(sqlite3.connect(self.path)) as db:
            pending=db.execute("SELECT id,payload,tries FROM outbox WHERE state='pending' ORDER BY rowid").fetchall()
            for k,raw,tries in pending:
                while tries<3:
                    if tries:
                        sleep(.05*2**(tries-1))
                    tries+=1
                    with db:
                        db.execute("UPDATE outbox SET tries=? WHERE id=?",(tries,k))
                    try:
                        status=self.send(json.loads(raw))
                    except (httpx.TransportError,OSError,sqlite3.Error):
                        status=0
                    if 200<=status<300:
                        state="sent"
                    elif status in (0,500,502,503,504):
                        state="pending" if tries<3 else "exhausted"
                    else:
                        state="rejected"
                    with db:
                        db.execute("UPDATE outbox SET state=?,http=? WHERE id=?",(state,status,k))
                    if state!="pending":
                        break

    def counts(self):
        with closing(sqlite3.connect(self.path)) as db:
            return dict(db.execute("SELECT state,count(*) FROM outbox GROUP BY state"))
