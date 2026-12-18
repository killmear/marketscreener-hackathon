"""Model selection uses train and validation only."""
import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import platform
import numpy as np
import joblib
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from src.common import ROOT, CFG, R, A, M, NAMES, CLASSES, write, digest
from src.data.prepare import load
from src.features.builder import NAMES as FEATURES
from src.models.core import scores, choose, rule


def train():
    st, tt, xt, yt = load("train")
    ids = np.flatnonzero((tt//60000+st) % CFG["train_stride"] == 0)
    ids = ids[np.argsort(tt[ids], kind="stable")]
    x, y = xt[ids], yt[ids]
    majority = int(np.bincount(yt+1).argmax()-1)
    sid, ts, xv, yv = load("validation")
    results = {"majority":scores(yv,np.full_like(yv,majority)), "rule":scores(yv,rule(xv))}
    print(results, flush=True)
    seed = CFG["seed"]
    settings = dict(max_iter=85, learning_rate=.09, max_leaf_nodes=15, min_samples_leaf=150,
                    l2_regularization=4., early_stopping=False, random_state=seed)
    candidates = [
        ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=350, random_state=seed)), True),
        ("hist_ohlcv", HistGradientBoostingClassifier(**settings), False),
        ("hist_rd", HistGradientBoostingClassifier(**settings), True)]
    best = -1
    grid = []
    for name, model, include_rd in candidates:
        cols = [i for i,f in enumerate(FEATURES) if include_rd or not f.startswith("rd")]
        model.fit(x[:,cols],y)
        assert list(model.classes_) == CLASSES
        p = model.predict_proba(xv[:,cols])
        for weight in CFG["decision_weights"]:
            pred = choose(p,weight)
            stats = scores(yv, pred)
            value = stats["macro_f1"]
            pair = (sid[1:]==sid[:-1]) & (np.diff(ts)==60000)
            switches = ((pred[1:]!=pred[:-1]) & pair).sum()/pair.sum()
            grid.append(dict(name=name, weight=weight, macro_f1=value, switch_rate=switches))
            if name not in results or value > results[name]["macro_f1"]:
                results[name] = dict(stats, weight=weight, switch_rate=switches)
            if value > best:
                best = value
                bundle = dict(model=model, cols=cols, weight=weight, name=name,
                              version=CFG["version"], majority=majority)
        print(name, results[name], flush=True)
    A.mkdir(exist_ok=True)
    artifact = A/(CFG["version"]+".joblib")
    joblib.dump(bundle, artifact, compress=3)
    write(R/"validation.json", dict(results=results, grid=grid))
    tracked = ["configs/config.json", "manifests/dataset-manifest.json", "manifests/train.json",
               "manifests/validation.json","manifests/label-definition.json","manifests/feature-schema.json",
               "src/train.py","src/common.py","src/features/builder.py","src/data/prepare.py",
               "src/labels/direction.py","src/models/core.py","reports/validation.json"]
    write(M/"model-manifest.json", dict(dataset=CFG["dataset"], timeframe="1m",
          version=CFG["version"], artifact=artifact.name, sha256=digest(artifact),
          python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
          seed=seed, training_size=len(y), majority=majority, name=bundle["name"],
          estimator=repr(bundle["model"]), columns=bundle["cols"],
          features=[FEATURES[i] for i in bundle["cols"]], weight=bundle["weight"],
          classes=CLASSES, mapping=NAMES, validation_macro_f1=best, hashes={k:digest(ROOT/k) for k in tracked}))
    print("Selected", bundle["name"], bundle["weight"], best)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        train()
