"""Report frozen v2 models on the known October holdout, never fit on these rows."""
import os
os.environ["OMP_NUM_THREADS"]="6"
import numpy as np
from src.common import M,R,MIN,NAMES,write,read,digest
from src.data.prepare import load as core_load
from src.models.core import choose,rule
from .models import release,PRIMARY,BACKUP,N,probability,classify,names
from .metrics import class_report
from .metrics import sequence_breaks,state_metrics,turn_event_metrics,decision_metrics,per_period
from .features import feature_names
from .constants import CONFIG as C, TF_MINUTES
from .prepare import load,D
from .direction import rule_baseline_direction
from .turn import rule_baseline_turn
from .fusion import RuleFusion
from .train import fusion_data


def nonoverlap(s,t,span):
    # Within each instrument, count disjoint full supports, without claiming independence.
    last=-1
    count=0
    for v in s.astype("int64")*10**13+t:
        if v>=last:
            count+=1
            last=v+span
    return count


def report(key,d,y,predictions,tf):
    ok=np.isfinite(y)
    if not ok.any():
        return dict(n=0)
    y=y[ok].astype(int)
    s,t=d["sid"][ok],d["t"][ok]
    step=TF_MINUTES[tf]*MIN
    brk=sequence_breaks(s,t,step)
    mapping=dict(zip([-1,0,1],names(key)))
    out=dict(n=len(y),symbols=len(np.unique(s)),excluded=len(ok)-len(y),
             nonoverlap=nonoverlap(s,t,step*(67 if key.startswith("turn") else 74)),methods={})
    for method,p in predictions.items():
        z=p[ok].astype(int)
        q=class_report(y,z,mapping)
        q["by_day"]=per_period(y,z,t)
        if key.startswith("turn"):
            q["events"]=turn_event_metrics(y,z,brk,tol=0)
            q["delay_minutes"]=TF_MINUTES[tf]
        elif key=="decision":
            q["decision"]=decision_metrics(y,z,brk)
        else:
            q["state"]=state_metrics(y,z,brk,mapping)
        out["methods"][method]=q
    print(key,len(y),{k:q["macro_f1"] for k,q in out["methods"].items()},flush=True)
    return out


def evaluate():
    models=release()
    b=release(backup=True)[BACKUP]
    out={}
    sid,t,x,y=core_load("test")
    main=models[PRIMARY]
    base=choose(probability(main,x),main["weight"])
    pred=classify(BACKUP,probability(b,x[:,b["main_indices"]]),b["tau"])
    out[BACKUP]=report(BACKUP,dict(sid=sid,t=t),y,dict(model=pred,primary=base,rule=rule(x),
                              majority=np.full(len(y),b["majority"])),"1m")
    for tf in TF_MINUTES:
        d=load(tf,"test")
        for task in ["direction","turn"]:
            key=task+"-"+tf
            if key==PRIMARY or key not in models:
                continue
            if not len(d["t"]):
                out[key]=dict(n=0)
                continue
            b=models[key]
            p=probability(b,d["X"])
            z=classify(key,p,b["tau"])
            if task=="turn":
                r=rule_baseline_turn(d["X"][:,N:],C["turn_label"]["significance_k"])
            else:
                fn=feature_names()
                r=rule_baseline_direction(d["X"][:,fn.index("rule_dir_z")],d["X"][:,fn.index("up_frac_10")],C["direction_label"])
            out[key]=report(key,d,d[task],dict(model=z,rule=r,majority=np.full(len(z),b["majority"])),tf)
        del d
    d,f=fusion_data(models,"test")
    b=models["decision"]
    z=classify("decision",probability(b,f),b["tau"])
    results=dict(model=z,rule=RuleFusion(*b["rule"]).predict(f),direction=choose(f[:,:3],main["weight"]),
                 turn=classify("turn-1m",f[:,3:6],models["turn-1m"]["tau"]),no_signal=np.zeros(len(z),int))
    out["decision"]=report("decision",d,d["decision"],results,"1m")
    out["decision"]["nonmissing_by_tf"]={k:int(np.isfinite(f[:,6+3*i]).sum()) for i,k in enumerate(("5m","15m","1h"))}
    np.savez(D/"decision-test.npz",t=d["t"],sid=d["sid"],features=f,**results)
    write(R/"extended.json",dict(release=digest(M/"extended-models.json"),results=out))


if __name__=="__main__":
    evaluate()
