"""Freeze the validation winner, then evaluate once on the final period."""
import os
os.environ["OMP_NUM_THREADS"]="6"
import sys
import numpy as np
import pandas as pd
from src.common import CFG, M, R, DATA, ROOT, NAMES, MIN, digest, read, write
from src.data.prepare import load, prepare
from src.infer import load_model
from src.models.core import scores, choose, rule


def freeze():
    m = read(M/"model-manifest.json")
    load_model()
    if any(digest(ROOT/k)!=v for k,v in m["hashes"].items()):
        raise ValueError("Changed inputs")
    return {p:digest(ROOT/p) for p in ["manifests/model-manifest.json","configs/protocol.md",
                                       "src/evaluate.py","src/infer.py"]}


def summary(a):
    if not len(a):
        return None
    return dict(n=len(a),mean=a.mean(),median=np.median(a),p90=np.percentile(a,90))


def runs(z, adjacent):
    starts=np.r_[0,np.flatnonzero(~adjacent | (np.diff(z)!=0))+1]
    length=np.diff(np.r_[starts,len(z)])
    return starts,dict(all=summary(length),**{name:summary(length[z[starts]==k-1])
                                             for k,name in enumerate(NAMES)})


def temporal(y,pred,adjacent):
    starts,true_runs=runs(y,adjacent)
    _,pred_runs=runs(pred,adjacent)
    switches=adjacent & (np.diff(pred)!=0)
    false=switches & (np.diff(y)==0)
    first=np.minimum.reduceat(np.where(y==pred,np.arange(len(y)),len(y)),starts)
    include=(y[starts]!=0) & np.r_[False,adjacent][starts]
    hit=include & (first<len(y))
    return dict(truth=true_runs,predicted=pred_runs,pairs=adjacent.sum(),changes=switches.sum(),
                change_rate=switches.sum()/max(1,adjacent.sum()),false_switches=false.sum(),
                false_per_1000=1000*false.sum()/max(1,adjacent.sum()),
                false_fraction=false.sum()/switches.sum() if switches.any() else None,
                events=include.sum(),missed=include.sum()-hit.sum(),
                miss_rate=1-hit.sum()/max(1,include.sum()) if include.any() else None,
                delay=summary(first[hit]-starts[hit]))


def groups(values,y,models,file):
    rows=[]
    for group,idx in pd.Series(values).groupby(values).indices.items():
        for name,z in models.items():
            s=scores(y[idx],z[idx])
            row=dict(group=group,method=name,n=len(idx),macro_f1=s["macro_f1"],
                     accuracy=s["accuracy"],balanced_accuracy=s["balanced_accuracy"])
            for lab,stat in s["classes"].items():
                row.update({lab+"_"+k:v for k,v in stat.items()})
            rows.append(row)
    pd.DataFrame(rows).to_csv(R/file,index=False)


def evaluate():
    if freeze()!=read(M/"frozen.json"):
        raise ValueError("Frozen release changed")
    prepare("test")
    sid,t,x,y=load("test")
    bundle=load_model()
    proba=bundle["model"].predict_proba(x[:,bundle["cols"]])
    pred=choose(proba,bundle["weight"])
    models={"majority":np.full_like(y,bundle["majority"]),"rule":rule(x),"ml":pred}
    same=(np.diff(sid)==0) & (np.diff(t)==MIN)
    report={k:dict(**scores(y,v),time=temporal(y,v,same)) for k,v in models.items()}
    conf=proba[np.arange(len(y)),pred+1]
    low=conf<CFG["low_confidence"]
    report["ml"]["confidence"]=dict(mean=conf.mean(),low_rate=low.mean(),
        low_accuracy=(pred[low]==y[low]).mean() if low.any() else None,
        high_accuracy=(pred[~low]==y[~low]).mean() if (~low).any() else None)
    write(R/"test.json",report)
    labels=list(read(M/"dataset-manifest.json")["symbols"])
    groups(np.array(labels)[sid],y,models,"by-symbol.csv")
    groups(pd.to_datetime(t,unit="ms",utc=True).normalize().to_numpy(dtype="datetime64[D]"),y,models,"by-day.csv")
    out=DATA/"predictions"
    out.mkdir(exist_ok=True,parents=True)
    np.savez(out/"test.npz",symbol=sid,timestamp=t,probabilities=proba,**models)
    print({k:v["macro_f1"] for k,v in report.items()})


if __name__=="__main__":
    if "--freeze" in sys.argv:
        write(M/"frozen.json",freeze())
    else:
        evaluate()
