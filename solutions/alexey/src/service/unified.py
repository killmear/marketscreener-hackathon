"""One local service, with a strict direction endpoint and a multi-model endpoint."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
import logging
import time
import threading
import sqlite3
import json
from pathlib import Path
from uuid import uuid4
from collections import Counter
import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import Field
from src.common import A,M,DATA,MIN,COLS,CFG,NAMES,valid
from src.service.app import Batch,Window,Strict,Timestamp,check,reject,create_app as base_app
from src.service.history import History
from src.features.builder import build
from src.extended.constants import TF_MINUTES
from src.extended.models import PRIMARY,BACKUP,release,probability,classify,names
from src.extended.features import build_features,build_turn_features
from src.extended.fusion import features_from_outputs,RuleFusion
from src.transport.outbox import Queue,key,loopback

log=logging.getLogger("uvicorn.error")


class Point(Strict):
    symbol:str
    timestamp:Timestamp
    closed:bool
    values:list[float]=Field(min_length=6,max_length=6)


class HistoryInput(Strict):
    symbol:str=Field(pattern=r"^\S+$",max_length=64)
    points:list[Point]=Field(min_length=1,max_length=100000)


class Runtime:
    def __init__(self,path,clock,fresh,models,send=None):
        self.clock,self.fresh,self.models=clock,fresh,models
        self.queue=Queue(path,send)
        self.queue.flush()
        self.history=History(path)
        self.primary=BACKUP if BACKUP in models else PRIMARY
        self.lock=threading.Lock()
        self.stats=Counter()

    def item(self,batch,item):
        pid=str(uuid4())
        if batch.timeframe!="1m" or batch.lookbackSteps!=64 or batch.featureColumns!=COLS:
            return reject("SCHEMA",pid)
        if item.get("state")=="WARMUP":
            return reject("WARMUP",pid)
        if "points" in item and "pointCount" not in item:
            item=item.copy()
            item["pointCount"]=item.pop("points")
        try:
            w=Window.model_validate(item)
            problem=check(w,batch.generatedAt,self.clock(),self.fresh)
            if problem:
                return reject(problem,pid)
            x=np.asarray(w.features,dtype="float64")
            if not valid(x).all():
                return reject("INVALID_DATA",pid)
        except (ValueError,TypeError,OverflowError):
            return reject("INVALID_DATA",pid)
        sym,end=w.symbol,w.windowEndTimestamp
        close=end+MIN
        def identity(task,tf,at,model):
            return dict(symbol=sym,timeframe=tf,kind=task,windowEndTimestamp=at,modelVersion=model["version"])
        first=identity("direction","1m",end,self.models[self.primary])
        previous=self.queue.find(key(first))
        if previous:
            return reject("DUPLICATE",previous[0]["processingId"])
        outputs=[]
        states={}
        def emit(model_key,task,tf,at,features,last,**extra):
            b=self.models[model_key]
            p=probability(b,features)
            code=int(classify(model_key,p,b.get("tau",b.get("weight")))[0])
            labels=names(model_key)
            obj=identity(task,tf,at,b)
            confidence=float(p[0,code+1])
            obj.update(schemaVersion="ms.result.v2",status="OK",processingId=pid,
                       windowClosedAt=at+MIN*TF_MINUTES[tf],createdAt=self.clock(),code=code,
                       label=labels[code+1],confidence=confidence,lowConfidence=confidence<CFG["low_confidence"],
                       probabilities=dict(zip(labels,p[0].tolist())),lastClose=float(last),**extra)
            obj["idempotencyKey"]=key(obj)
            outputs.append(obj)
            return p
        if self.primary==BACKUP:
            x[:,0]=0.0
        f=build(x)
        if self.primary==BACKUP:
            ix=self.models[BACKUP]["main_indices"]
            f=f[:,ix]
        a=emit(self.primary,"direction","1m",end,f,x[-1,4])
        # Optional diagnostic only. Never used as a decision input.
        prev=self.queue.find(key(identity("direction","1m",end-MIN,self.models[self.primary])))
        outputs[0]["smoothedCode"]=(prev[0]["smoothedCode"] if prev and outputs[0]["confidence"]<.4
                                     else outputs[0]["code"])
        if self.primary==PRIMARY:
            try:
                agg=self.history.ingest(sym,w.timestamps,w.features,batch.generatedAt)
            except ValueError as exc:
                return reject(str(exc),pid)
            turnx=np.column_stack([build_features(x),build_turn_features(x)])
            b=emit("turn-1m","turn","1m",end,turnx,x[-1,4],candidateTimestamp=end-MIN)
            higher={}
            used={}
            for tf,n in TF_MINUTES.items():
                if tf=="1m":
                    continue
                step=n*MIN
                win=agg.window(sym,tf)
                k="direction-"+tf
                states[tf]={"window":win["state"],"model":k in self.models,"points":win["points"]}
                if win["state"]!="READY" or k not in self.models:
                    continue
                if win["closeTimestamp"]!=close//step*step:
                    states[tf]["window"]="STALE"
                    continue
                v=win["features"]
                at=win["windowEndTimestamp"]
                fx=build_features(v)
                if close%step==0:
                    hp=emit(k,"direction",tf,at,fx,v[-1,4],rdOHLC=win["rd_ohlc_last"])
                    emit("turn-"+tf,"turn",tf,at,np.column_stack([fx,build_turn_features(v)]),
                         v[-1,4],candidateTimestamp=at-step)
                else:
                    hp=probability(self.models[k],fx)
                higher[tf]=(hp,np.array([(close-win["closeTimestamp"])/MIN]))
                used[tf]={"closedAt":win["closeTimestamp"],"version":self.models[k]["version"]}
            fusion=features_from_outputs(a,b,higher)
            dec=self.models["decision"]
            rule=int(RuleFusion(*dec["rule"]).predict(fusion)[0])
            emit("decision","decision","1m",end,fusion,x[-1,4],ruleCode=rule,
                 inputs={"direction":self.models[PRIMARY]["version"],"turn":self.models["turn-1m"]["version"],
                         "closedAt":close,"higher":used,"activeColumns":dec["cols"]})
        if self.clock()-close>self.fresh:
            return reject("STALE",pid)
        self.queue.enqueue(outputs)
        self.queue.flush()
        status=[self.queue.find(m["idempotencyKey"])[1] for m in outputs]
        if any(s!="sent" for s in status):
            return dict(**reject("DELIVERY_FAILED",pid),delivery=status)
        return dict(status="OK",processingId=pid,results=outputs,timeframes=states)


def create_app(db=None,clock=lambda:time.time_ns()//1000000,backup=None,send=None,directory=None):
    path=Path(db or os.getenv("MS_DB",DATA/"shadow.sqlite"))
    folder=Path(directory or os.getenv("MS_ARTIFACTS",A))
    mode=os.getenv("MS_DIRECTION_FEATURE_SET","all")
    if backup is None:
        if mode not in ("all","no_rd"):
            raise ValueError("Invalid feature mode")
        backup=mode=="no_rd"
    app=FastAPI(title="MarketScreener OHLCV") if backup else base_app(db=path,clock=clock,directory=folder)
    app.title="MarketScreener Unified"
    app.version="2.0"
    engine=None
    try:
        models=release(folder,M,backup)
        if send is None and os.getenv("MS_TRANSPORT","local")=="loopback":
            send=loopback
        engine=Runtime(path,clock,int(os.getenv("MS_FRESH_MS","90000")),models,send)
    except Exception as exc:
        log.error(json.dumps({"event":"extended_unavailable","type":type(exc).__name__}))
    app.state.engine=engine

    @app.exception_handler(RequestValidationError)
    async def invalid(request,exc):
        return JSONResponse(reject("INVALID_ENVELOPE",str(uuid4())),422)

    @app.get("/v1/ready")
    def readiness():
        if not engine:
            return JSONResponse({"status":"unavailable","reason":"MISSING_OR_INCOMPATIBLE_RELEASE"},503)
        return dict(status="ready",mode=engine.primary,models={k:b["version"] for k,b in engine.models.items()})

    @app.get("/metrics")
    def metrics():
        return dict(requests=dict(engine.stats),delivery=engine.queue.counts()) if engine else {"ready":False}

    @app.post("/v1/history")
    def backfill(payload:HistoryInput):
        if not engine or backup:
            return JSONResponse({"reason":"HISTORY_DISABLED"},503)
        if any(p.symbol!=payload.symbol or not p.closed for p in payload.points):
            return JSONResponse({"reason":"INVALID_HISTORY"},422)
        try:
            with engine.lock:
                agg=engine.history.ingest(payload.symbol,[p.timestamp for p in payload.points],
                                           [p.values for p in payload.points],clock(),backfill=True)
                return dict(symbol=payload.symbol,missing=engine.history.missing(payload.symbol),
                            windows={tf:agg.window(payload.symbol,tf)["state"] for tf in agg.tfs})
        except (ValueError,OverflowError):
            return JSONResponse({"reason":"INVALID_HISTORY_OR_CONFLICT"},422)

    @app.post("/v1/windows")
    def windows(batch:Batch):
        if not engine:
            return JSONResponse(reject("MISSING_OR_INCOMPATIBLE_RELEASE",str(uuid4())),503)
        results=[]
        with engine.lock:
            for item in batch.items:
                started=time.perf_counter()
                try:
                    r=engine.item(batch,item)
                except (ValueError,ArithmeticError,sqlite3.Error,TypeError,RuntimeError):
                    r=reject("PROCESSING_FAILED",str(uuid4()))
                results.append(r)
                engine.stats[r.get("reason",r["status"])]+=1
                log.info(json.dumps(dict(processingId=r["processingId"],status=r["status"],reason=r.get("reason"),
                                         ms=round((time.perf_counter()-started)*1000,2))))
        return {"items":results}

    if backup:
        app.get("/health")(lambda:{"status":"alive"})
        app.get("/ready")(readiness)
        app.post("/predict")(windows)
    return app
