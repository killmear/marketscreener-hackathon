import os
import time
import logging
import json
import sqlite3
from uuid import uuid4
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from src.common import DATA, A, M, MIN
from src.infer import load_model, predict
from src.transport.mock import Inbox, deliver, DeliveryError

from src.service.adapter import Incoming, normalize, reject, monitor_window

log = logging.getLogger("uvicorn.error")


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
        try:
            w, skipped, limit = normalize(batch, item, pid, clock(), freshness)
            if skipped:
                return skipped
            issue = monitor_window(batch, w, inbox.path, clock())
            if issue:
                return reject(issue, pid)
            key = (w.symbol,"1m",w.windowEndTimestamp,model["version"])
            prev = inbox.get(key)
            if prev:
                return reject("DUPLICATE",prev["processingId"])
            pred = predict(model,w.features)
            created = clock()
            if created-w.windowEndTimestamp-MIN>limit:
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
    def run(batch:Incoming):
        results = []
        for i,item in enumerate(batch.items):
            start = time.perf_counter()
            result = handle(batch,item,str(uuid4()))
            results.append(result)
            log.info(json.dumps(dict(processingId=result["processingId"],status=result["status"],
                                     reason=result.get("reason"),sourceReason=result.get("sourceReason"),
                                     ms=round(1000*(time.perf_counter()-start),2))))
        return {"items":results}
    return app
