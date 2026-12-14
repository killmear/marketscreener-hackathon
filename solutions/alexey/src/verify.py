"""Check release integrity and replay one real validation window per available symbol locally."""
import numpy as np
from src.common import DATA, M, NAMES, read
from src.data.prepare import load
from src.evaluate import freeze
from src.features.builder import build
from src.infer import load_model, predict
from src.models.core import choose


def main():
    if freeze()!=read(M/"frozen.json"):
        raise ValueError("Frozen sources changed")
    sid,t,x,_=load("validation")
    symbols=list(read(M/"dataset-manifest.json")["symbols"])
    b=load_model()
    _,ids=np.unique(sid,return_index=True)
    p=b["model"].predict_proba(x[ids][:,b["cols"]])
    expected=choose(p,b["weight"])
    for j,i in enumerate(ids):
        a=np.load(DATA/"processed"/(symbols[sid[i]]+".npy"))
        end=np.searchsorted(a[:,0],t[i])+1
        window=a[end-64:end,1:]
        np.testing.assert_array_equal(build(window)[0],x[i])
        result=predict(b,window)
        np.testing.assert_allclose([result["probabilities"][k] for k in NAMES],p[j],atol=1e-12,rtol=0)
        np.testing.assert_equal(result["direction"],expected[j])
    print("Validated offline/online features, probabilities and classes on",len(ids),"instruments")


if __name__=="__main__":
    main()
