"""Frozen estimators shared by offline evaluation and FastAPI."""
import joblib
import numpy as np
from src.common import A, M, ROOT, NAMES, read, digest
from src.models.core import choose
from src.features.builder import NAMES as MAIN
from src.infer import load_model
from .features import feature_names,turn_feature_names
from .fusion import DECISION_INPUTS

N=len(feature_names())
TURN=["TURN_DOWN","NO_TURN","TURN_UP"]
DEC=["SELL","NO_SIGNAL","BUY"]
BACKUP="direction-1m-no_rd"
PRIMARY="direction-1m"


def names(key):
    return TURN if key.startswith("turn") else DEC if key=="decision" else NAMES


def columns(key):
    if key==BACKUP:
        return [s for s in MAIN if not s.startswith("rd")]
    if key=="decision":
        return DECISION_INPUTS
    return feature_names()+(turn_feature_names() if key.startswith("turn") else [])


def classify(key,p,tau):
    if key in (BACKUP,PRIMARY):
        return choose(p,tau)
    if key.startswith("direction"):
        return np.where(p.max(1)>=tau,p.argmax(1)-1,0).astype("int8")
    up=(p[:,2]>=tau)&(p[:,2]>=p[:,0])
    down=(p[:,0]>=tau)&(p[:,0]>p[:,2])
    return up.astype("int8")-down.astype("int8")


def probability(bundle,x):
    p=bundle["model"].predict_proba(x[:,bundle["cols"]])
    if not np.isfinite(p).all() or not np.allclose(p.sum(1),1):
        raise ValueError("invalid probability")
    return p


def release(directory=A,manifest=M,backup=False):
    m=read(manifest/"extended-models.json")
    if (m["schema"]!=digest(manifest/"extended-schema.json") or
        m["primary"]!=digest(manifest/"model-manifest.json") or
        any(digest(ROOT/path)!=value for path,value in m["code"].items())):
        raise ValueError("Incompatible extended release")
    models={} if backup else {PRIMARY:load_model(directory,manifest)}
    for key,info in m["models"].items():
        if (key==BACKUP)!=backup:
            continue
        file=directory/(key+"-v2.joblib")
        if digest(file)!=info["sha256"] or info["classes"]!=names(key):
            raise ValueError("Artifact mismatch")
        b=joblib.load(file)
        if (b["key"]!=key or b["tau"]!=info["tau"] or list(b["model"].classes_)!=[-1,0,1]
            or b["model"].n_features_in_!=len(b["cols"]) or info["features"]!=[columns(key)[i] for i in b["cols"]]):
            raise ValueError("Model schema mismatch")
        b["version"]=info["version"]
        models[key]=b
    required={BACKUP} if backup else {PRIMARY,"turn-1m","decision"}
    if not required<=models.keys():
        raise ValueError("incomplete model set")
    return models
