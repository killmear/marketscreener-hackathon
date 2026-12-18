"""Frozen ablation: score existing models and clones with extra features, with fixed decision weights."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="4"
import sys
import joblib
import numpy as np
from sklearn.base import clone
from concurrent.futures import ProcessPoolExecutor
from dataset import LAB,CACHE,sample,read,write,digest,M,MIN
from patterns import GROUPS,NAMES
from src.infer import load_model
from src.common import R
from src.extended.models import release,BACKUP
from src.models.core import choose,scores
from src.features.builder import NAMES as CORE

MODELS=["base",*GROUPS,"all","no_rd","no_rd_all"]
ART=LAB/"artifacts"
ART.mkdir(exist_ok=True)
def config(name):
    nr=name.startswith("no_rd")
    added=GROUPS[name] if name in GROUPS else NAMES if name.endswith("all") else []
    return ([i for i,f in enumerate(CORE) if not nr or not f.startswith("rd")],
            [NAMES.index(f) for f in added],4. if nr else 3.4)

def arrays(split):
    meta=read(LAB/(split+"-audit.json"))
    feat=CACHE/(split+".npy")
    assert meta["features"]==digest(feat) and meta["code"]==digest(LAB/"patterns.py")
    assert meta["source"]==digest(M/(split+".json"))
    return (*sample(split),np.load(feat,mmap_mode="r"))

def matrix(name,x,p):
    ix,j,_=config(name)
    if not j:
        return x if len(ix)==x.shape[1] else x[:,ix]
    return np.column_stack((x[:,ix],p[:,j]))

def metrics(s,t,y,z):
    result=scores(y,z)
    pair=(s[1:]==s[:-1])&(np.diff(t)==MIN)
    changes=pair&(z[1:]!=z[:-1])
    false=changes&(y[1:]==y[:-1])
    return dict(**result,switches_1000=1000*changes.sum()/pair.sum(),false_1000=1000*false.sum()/pair.sum(),
                direction_precision=(z[z!=0]==y[z!=0]).mean(),direction_share=(z!=0).mean())

def run_single(name,split):
    ix,j,weight=config(name)
    path=ART/(name+".joblib")
    if name=="base":
        model=load_model()["model"]
    elif name=="no_rd":
        model=release(backup=True)[BACKUP]["model"]
    elif split=="validation":
        _,_,x,y,p=arrays("train")
        model=clone(load_model()["model"])
        model.fit(matrix(name,x,p),y)
        del x,y,p
        joblib.dump(dict(model=model,weight=weight,base_features=[CORE[k] for k in ix],
                         extra_features=[NAMES[k] for k in j]),path,compress=3)
    else:
        assert digest(path)==read(LAB/"locked.json")["artifact_hashes"][name]
        model=joblib.load(path)["model"]
    s,t,x,y,p=arrays(split)
    assert list(model.classes_)==[-1,0,1]
    proba=model.predict_proba(matrix(name,x,p))
    pred=choose(proba,weight)
    np.save(CACHE/(split+"_"+name+"_pred.npy"),pred)
    r=metrics(s,t,y,pred)
    days=t//86400000
    r["daily"]={}
    for d in np.unique(days):
        a=days==d
        r["daily"][str(np.datetime64(int(d),"D"))]=metrics(s[a],t[a],y[a],pred[a])
    r["columns"]=len(ix)+len(j)
    r["weight"]=weight
    print(split,name,round(r["macro_f1"],6),flush=True)
    return r

def drive(split):
    if split=="test":
        lock=read(LAB/"locked.json")
        assert lock["validation"]==digest(LAB/"validation.json")
        assert lock["source"]==digest(LAB/"experiment.py")
    with ProcessPoolExecutor(max_workers=int(os.environ.get("PATTERN_WORKERS","3"))) as pool:
        results=dict(zip(MODELS,pool.map(run_single,MODELS,[split]*len(MODELS))))
    write(LAB/(split+".json"),results)
    if split=="validation":
        reference=read(M/"model-manifest.json")["validation_macro_f1"]
        curve=read(M/"extended-models.json")["models"][BACKUP]["curve"]
        reserve=next(score for score,weight in curve if weight==config("no_rd")[2])
        assert abs(results["base"]["macro_f1"]-reference)<1e-10
        assert abs(results["no_rd"]["macro_f1"]-reserve)<1e-10
        candidates=MODELS[:6]
        chosen=max(candidates,key=lambda k:results[k]["macro_f1"])
        write(LAB/"locked.json",dict(selected=chosen,validation=digest(LAB/"validation.json"),
             source=digest(LAB/"experiment.py"),artifact_hashes={k:digest(ART/(k+".joblib")) for k in MODELS if k not in ("base","no_rd")},
             reference=read(M/"model-manifest.json")["sha256"],
             reserve=read(M/"extended-models.json")["models"][BACKUP]["sha256"],
             scope="1m, fixed 0.2%, 7/10, same 64 closed bars, same estimator and threshold as reference. No refit on test."))
        print("Validation selection:",chosen,flush=True)
    else:
        assert abs(results["base"]["macro_f1"]-read(R/"test.json")["ml"]["macro_f1"])<1e-10

if __name__=="__main__":
    for split in (sys.argv[1:] or ["validation","test"]):
        drive(split)
