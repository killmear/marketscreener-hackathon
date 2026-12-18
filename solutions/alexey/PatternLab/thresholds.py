"""Compare operating points of the frozen indicator model. All choices use validation only."""
import joblib
import numpy as np
from experiment import arrays, matrix, metrics, ART
from dataset import LAB, digest, read, write
from src.models.core import choose

GRID=[i/100 for i in range(280,361,5)]
TOLERANCE=0.001

def select(curve):
    best=max(curve,key=lambda r:r["macro_f1"])
    eligible=[r for r in curve if r["macro_f1"]>=best["macro_f1"]-TOLERANCE]
    quiet=min(eligible,key=lambda r:r["false_1000"])
    return {"reference":3.4,"max_f1":best["weight"],"fewer_switches":quiet["weight"]}

def evaluate(split,model,weights):
    sid,t,x,y,p=arrays(split)
    probs=model.predict_proba(matrix("indicators",x,p))
    rows=[]
    for weight in weights:
        pred=choose(probs,weight)
        row=metrics(sid,t,y,pred)
        rows.append(dict(weight=weight,**row))
    return rows

if __name__=="__main__":
    lock=read(LAB/"locked.json")
    path=ART/"indicators.joblib"
    if lock["selected"]!="indicators" or digest(path)!=lock["artifact_hashes"]["indicators"]:
        raise ValueError("Check qualification and model hash")
    m=joblib.load(path)["model"]
    val=evaluate("validation",m,GRID)
    chosen=select(val)
    frozen=LAB/"threshold-selection.json"
    write(frozen,dict(indicators_sha256=digest(path),source_sha256=digest(LAB/"thresholds.py"),
                      tolerance=TOLERANCE,validation=val,choices=chosen))
    print("Selected on validation",chosen,flush=True)
    tested=evaluate("test",m,sorted(set(read(frozen)["choices"].values())))
    write(LAB/"threshold-check.json",dict(selection_sha256=digest(frozen),test=tested))
    for k,data in [("validation",val),("test",tested)]:
        for row in data:
            if row["weight"] in chosen.values():
                print(k,*(row[i] for i in ["weight","macro_f1","false_1000","accuracy","balanced_accuracy","direction_precision","direction_share"]))
