"""Local challenger inference for a single already closed READY window, without publishing."""
import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
from dataset import LAB,digest,read
from patterns import patterns,NAMES
from src.common import NAMES as LABELS,COLS
from src.features.builder import build,NAMES as CORE
from src.models.core import choose
from pydantic import TypeAdapter
from src.service.adapter import Incoming, normalize

def predict(body,now):
    b=TypeAdapter(Incoming).validate_python(body)
    if (b.timeframe,b.featureColumns,b.lookbackSteps)!=("1m",COLS,64) or len(b.items)!=1:
        raise ValueError("one 1m window required")
    w,problem,_=normalize(b,b.items[0],"local",now,90000)
    if problem:
        raise ValueError(problem["reason"])
    lock=read(LAB/"locked.json")
    name=lock["selected"]
    if name=="base":
        raise ValueError("no challenger selected, use Unified")
    path=LAB/"artifacts"/(name+".joblib")
    if digest(path)!=lock["artifact_hashes"][name] or digest(LAB/"patterns.py")!=read(LAB/"train-audit.json")["code"]:
        raise ValueError("changed artifact or feature code")
    model=joblib.load(path)
    a=build(w.features)[:,[CORE.index(k) for k in model["base_features"]]]
    b=patterns(w.features)[:,[NAMES.index(k) for k in model["extra_features"]]]
    p=model["model"].predict_proba(np.column_stack((a,b)))
    code=int(choose(p,model["weight"])[0])
    return dict(experiment=name,symbol=w.symbol,windowEndTimestamp=w.windowEndTimestamp,code=code,
                direction=LABELS[code+1],confidence=p[0,code+1],probabilities=dict(zip(LABELS,p[0].tolist())))

if __name__=="__main__":
    if len(sys.argv)>1:
        data=read(Path(sys.argv[1]))
    else:
        from src.demo import fixture
        data=fixture(time.time_ns()//1000000)
    print(json.dumps(predict(data,time.time_ns()//1000000),indent=2))
