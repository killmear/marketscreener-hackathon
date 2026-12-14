import os
import time
import logging
import json
import sqlite3
from uuid import uuid4
from pathlib import Path
from typing import Annotated
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from src.common import CFG, DATA, A, M, COLS, MIN
from src.infer import load_model, predict
from src.transport.mock import Inbox, deliver, DeliveryError

log = logging.getLogger("uvicorn.error")
Timestamp = Annotated[int, Field(gt=0,lt=10**14)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Batch(Strict):
    timeframe: str
    lookbackSteps: int
    featureColumns: list[str]
    generatedAt: Timestamp
    items: list[dict] = Field(min_length=1,max_length=256)


class Window(Strict):
    symbol: str = Field(min_length=1,max_length=64, pattern=r"^\S+$")
    state: str
    reason: str | None
    pointCount: int
    windowStartTimestamp: Timestamp
    windowEndTimestamp: Timestamp
    timestamps: list[Timestamp]
    pointSymbols: list[str]
    closed: list[bool]
    features: list[list[float]]


def check(w, generated, now, freshness):
    if w.state!="READY":
        return "WARMUP" if w.state=="WARMUP" else "NOT_READY"
    if (w.pointCount!=64 or any(len(z)!=64 for z in [w.timestamps,w.features,w.closed,w.pointSymbols])
        or any(len(row)!=6 for row in w.features)):
        return "SHAPE"
    if any(s!=w.symbol for s in w.pointSymbols):
        return "MIXED_SYMBOL"
    ts = w.timestamps
    if ts[0]!=w.windowStartTimestamp or ts[-1]!=w.windowEndTimestamp or ts[0]%MIN:
        return "TIMESTAMP"
    if any(b-a!=MIN for a,b in zip(ts,ts[1:])):
        return "GAP_OR_DUPLICATE"
    if not all(w.closed) or ts[-1]+MIN>generated or generated>now:
        return "UNCLOSED_OR_FUTURE"
    if now-(ts[-1]+MIN)>freshness:
        return "STALE"


def reject(reason, pid):
    return dict(status="SKIPPED",reason=reason,processingId=pid)


def create_app(db=None, directory=None, manifest=M, clock=lambda:time.time_ns()//1000000, handler=None):
    app = FastAPI(title="MarketScreener • direction 1m",version="1.0")
    freshness = int(os.getenv("MS_FRESH_MS","90000"))
    model = None
    error = None
    inbox = None
    try:
        model = load_model(Path(directory or os.getenv("MS_ARTIFACTS",A)),manifest)
        inbox = Inbox(db or os.getenv("MS_DB",DATA/"shadow.sqlite"))
    except FileNotFoundError:
        error = "MISSING_RELEASE"
    except (sqlite3.Error,OSError):
        error = "STORAGE_ERROR"
    except Exception:
        error = "INCOMPATIBLE_RELEASE"

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(status_code=422,content=reject("INVALID_ENVELOPE",str(uuid4())))

    @app.get("/health")
    def health():
        return {"status":"alive"}

    @app.get("/ready")
    def ready():
        if error:
            return JSONResponse(status_code=503,content={"status":"unavailable","reason":error})
        return {"status":"ready","version":model["version"]}

    def handle(batch, item, pid):
        if error:
            return reject(error,pid)
        if batch.timeframe!="1m" or batch.lookbackSteps!=64 or batch.featureColumns!=COLS:
            return reject("SCHEMA",pid)
        if item.get("state")=="WARMUP":
            return reject("WARMUP",pid)
        try:
            w = Window.model_validate(item)
            problem = check(w,batch.generatedAt,clock(),freshness)
            if problem:
                return reject(problem,pid)
            key = (w.symbol,"1m",w.windowEndTimestamp,model["version"])
            prev = inbox.get(key)
            if prev:
                return reject("DUPLICATE",prev["processingId"])
            pred = predict(model,w.features)
            created = clock()
            if created-w.windowEndTimestamp-MIN>freshness:
                return reject("STALE",pid)
            result = dict(schemaVersion="direction.result.v1",modelVersion=model["version"],
                          status="OK",symbol=w.symbol,timeframe="1m",processingId=pid,
                          windowEndTimestamp=w.windowEndTimestamp,windowClosedAt=w.windowEndTimestamp+MIN,
                          createdAt=created,lastClose=w.features[-1][4],**pred)
            status = deliver(result,handler or inbox.receive)
            if status==200:
                return reject("DUPLICATE",inbox.get(key)["processingId"])
            return result
        except (ValidationError,ValueError,TypeError,OverflowError,FloatingPointError):
            return reject("INVALID_DATA",pid)
        except (DeliveryError,sqlite3.Error):
            return reject("DELIVERY_FAILED",pid)
        except Exception:
            return reject("INFERENCE_FAILED",pid)

    @app.post("/predict")
    def run(batch:Batch):
        results = []
        for i,item in enumerate(batch.items):
            start = time.perf_counter()
            result = handle(batch,item,str(uuid4()))
            results.append(result)
            log.info(json.dumps(dict(processingId=result["processingId"],status=result["status"],
                                     reason=result.get("reason"),ms=round(1000*(time.perf_counter()-start),2))))
        return {"items":results}
    return app
