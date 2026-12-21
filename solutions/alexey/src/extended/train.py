"""Fit chronological base models, freeze them, then learn the fusion from later probabilities."""
import os
os.environ["OMP_NUM_THREADS"]="6"
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from src.common import A, M, R, ROOT, MIN, CFG, read, write,digest
from src.data.prepare import load as load_core
from src.models.core import scores
from src.infer import load_model
from src.features.builder import NAMES as MAIN
from .models import BACKUP,PRIMARY,N,classify,columns,names,probability
from .constants import CONFIG as C,TF_MINUTES
from .prepare import load,CUT
from .fusion import HTF,features_from_outputs,RuleFusion


def align(t,sid,h,p,step,cut=None):
    """Match only the most recent UTC bucket that should be closed at this minute."""
    closed=t+MIN
    target=closed//step*step
    def keys(symbol,time):
        return symbol.astype("int64")*10**9+time//MIN
    src=keys(h["sid"],h["t"]+step)
    dest=keys(sid,target)
    idx=np.minimum(np.searchsorted(src,dest),len(src)-1)
    ok=src[idx]==dest
    if cut is not None:
        ok&=(t<cut)|(target-64*step>=cut)
    vals=np.full((len(t),3),np.nan)
    vals[ok]=p[idx[ok]]
    return vals,np.where(ok,(closed-target)/MIN,np.nan)


def fusion_data(models,split):
    d=load("1m",split)
    high={}
    for tf in HTF:
        key="direction-"+tf
        if key not in models:
            continue
        h=load(tf,split)
        if len(h["t"]):
            hp=probability(models[key],h["X"])
            high[tf]=align(d["t"],d["sid"],h,hp,TF_MINUTES[tf]*MIN,CUT if split=="validation" else None)
    a=probability(models[PRIMARY],d["main"])
    b=probability(models["turn-1m"],d["X"])
    return d,features_from_outputs(a,b,high)


def fit(key,x,y,v,z,grid,balanced,cols=None):
    if cols is None:
        cols=list(range(x.shape[1]))
    model=HGB(**C["hgb"],random_state=C["seed"],class_weight="balanced" if balanced else None)
    model.fit(x[:,cols],y)
    assert list(model.classes_)==[-1,0,1]
    p=model.predict_proba(v[:,cols])
    curve=[(float(scores(z,classify(key,p,t))["macro_f1"]),t) for t in grid] if len(z) else []
    tau=max(curve)[1] if curve else .5
    return dict(model=model,key=key,cols=cols,tau=tau,majority=int(np.bincount(y+1).argmax()-1),
                train=len(y),validation=len(z),curve=curve)


def backup():
    sid,t,x,y=load_core("train")
    ids=np.flatnonzero((t//MIN+sid)%CFG["train_stride"]==0)
    ids=ids[np.argsort(t[ids],kind="stable")]
    _,_,v,z=load_core("validation")
    ix=[i for i,f in enumerate(MAIN) if not f.startswith("rd")]
    m=HGB(max_iter=85,learning_rate=.09,max_leaf_nodes=15,min_samples_leaf=150,l2_regularization=4,
          early_stopping=False,random_state=CFG["seed"])
    m.fit(x[ids][:,ix],y[ids])
    p=m.predict_proba(v[:,ix])
    curve=[(float(scores(z,classify(BACKUP,p,w))["macro_f1"]),w) for w in CFG["decision_weights"]]
    return dict(model=m,key=BACKUP,cols=list(range(len(ix))),main_indices=ix,tau=max(curve)[1],
                majority=int(np.bincount(y+1).argmax()-1),train=len(ids),validation=len(z),curve=curve)


def run():
    models={PRIMARY:load_model()}
    info,skipped={},{}
    def save(b):
        key=b["key"]
        file=A/(key+"-v2.joblib")
        joblib.dump(b,file,compress=3)
        sha=digest(file)
        info[key]=dict(sha256=sha,version=key+"-v2-"+sha[:10],classes=names(key),
                       features=[columns(key)[i] for i in b["cols"]],params=b["model"].get_params(),
                       **{k:v for k,v in b.items() if k not in ("model","cols","key")})
        models[key]=b
        print(key,b["train"],b["validation"],b["tau"],max(b["curve"],default=None),flush=True)
    save(backup())
    for tf in TF_MINUTES:
        a,v=load(tf,"train"),load(tf,"validation")
        for task in (["turn"] if tf=="1m" else ["direction","turn"]):
            key=task+"-"+tf
            if task not in a:
                skipped[key]="no complete train windows"
                continue
            idx=np.flatnonzero(np.isfinite(a[task]))
            idx=idx[np.argsort(a["t"][idx],kind="stable")]
            if len(idx)<C["min_train"] or len(np.unique(a[task][idx]))!=3:
                skipped[key]="not enough train labels"
                continue
            end=N if task=="direction" else a["X"].shape[1]
            valid=np.isfinite(v[task]) if task in v else np.zeros(0,bool)
            vx=v["X"][valid,:end] if valid.any() else np.empty((0,end))
            vy=v[task][valid].astype(int) if valid.any() else np.empty(0,int)
            save(fit(key,a["X"][idx,:end],a[task][idx].astype(int),vx,vy,C[task+"_grid"],task=="direction"))
    d,x=fusion_data(models,"validation")
    t=d["t"]
    # All base estimators were trained before 20 October. No hard classes as training inputs.
    ok=np.isfinite(d["decision"])
    tr=np.flatnonzero(ok&(t+11*MIN<=CUT))
    tr=tr[np.argsort(t[tr],kind="stable")]
    tune=ok&(t-63*MIN>=CUT)
    y=d["decision"][tr].astype(int)
    z=d["decision"][tune].astype(int)
    cols=np.flatnonzero(np.isfinite(x[tr]).mean(0)>=.01).tolist()
    b=fit("decision",x[tr],y,x[tune],z,C["decision_grid"],True,cols)
    rule_curve=[]
    for td in (.14,.18,.22,.26,.30,.34,.40,.45,.5):
        for tt in (.3,.5):
            pred=RuleFusion(td,tt,.6).predict(x[tune])
            rule_curve.append((float(scores(z,pred)["macro_f1"]),td,tt))
    b["rule"]=[*max(rule_curve)[1:],.6]
    b["rule_curve"]=rule_curve
    save(b)
    paths=["configs/extended.json"]+["src/extended/"+p+".py" for p in
           ("constants","aggregate","features","direction","turn","decision","fusion","prepare","models","train")]
    write(M/"extended-models.json",dict(version="unified-2",schema=digest(M/"extended-schema.json"),
          primary=digest(M/"model-manifest.json"),data=digest(M/"derived-timeframes-manifest.json"),
          code={path:digest(ROOT/path) for path in paths},models=info,unavailable=skipped))
    print("Unavailable",skipped)


if __name__=="__main__":
    run()
