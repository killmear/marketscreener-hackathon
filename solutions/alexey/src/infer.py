"""Load only a trusted local release. Digests detect accidental changes."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
import sys
import json
from pathlib import Path
import numpy as np
import joblib
import sklearn
from src.common import A, ROOT, M, NAMES, CLASSES, CFG, read, digest
from src.features.builder import build, schema
from src.models.core import choose


def load_model(directory=A, manifest=M):
    m = read(manifest/"model-manifest.json")
    if (m["version"] != CFG["version"] or m["timeframe"]!="1m"
        or m["classes"]!=CLASSES or m["mapping"]!=NAMES or m["sklearn"]!=sklearn.__version__
        or m["numpy"]!=np.__version__ or m["artifact"] != CFG["version"]+".joblib"
        or read(manifest/"feature-schema.json") != schema()):
        raise ValueError("incompatible release")
    for k in ("feature-schema.json","label-definition.json"):
        if digest(manifest/k)!=m["hashes"]["manifests/"+k]:
            raise ValueError("schema checksum")
    for k in ("src/features/builder.py","src/common.py","src/models/core.py","configs/config.json"):
        if digest(ROOT/k)!=m["hashes"][k]:
            raise ValueError("pipeline checksum")
    path = directory/m["artifact"]
    if m["sha256"] != digest(path):
        raise ValueError("model checksum")
    b = joblib.load(path)
    if (b["version"]!=m["version"] or b["cols"]!=m["columns"] or b["weight"]!=m["weight"]
        or b["name"]!=m["name"] or list(b["model"].classes_)!=CLASSES
        or b["model"].n_features_in_!=len(b["cols"])
        or [schema()["names"][i] for i in b["cols"]]!=m["features"]):
        raise ValueError("incompatible estimator")
    return b


def predict(bundle, window):
    if np.shape(window) != (64,6):
        raise ValueError("shape")
    f = build(window)
    p = bundle["model"].predict_proba(f[:,bundle["cols"]])
    if not np.isfinite(p).all() or not np.isclose(p.sum(),1):
        raise ValueError("invalid probabilities")
    code = int(choose(p,bundle["weight"])[0])
    conf = float(p[0,code+1])
    return dict(direction=code, label=NAMES[code+1], confidence=conf,
                probabilities=dict(zip(NAMES,p[0].tolist())), lowConfidence=conf<CFG["low_confidence"])


if __name__=="__main__":
    from src.service.app import create_app
    from fastapi.testclient import TestClient
    with TestClient(create_app()) as client:
        response = client.post("/predict", json=read(Path(sys.argv[1])))
        print(json.dumps(response.json(),indent=2))
