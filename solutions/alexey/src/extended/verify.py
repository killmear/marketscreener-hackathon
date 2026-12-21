"""Verify the split boundary and real, held-out rows through the combined service."""
import os
os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import tempfile
import numpy as np
from fastapi.testclient import TestClient
from src.common import MIN,DATA,M,read
from src.data.prepare import BOUNDS
from src.service.unified import create_app
from src.showcase import history,envelope
from .constants import CONFIG as C
from .prepare import D
from .turn import turn_labels


def check_boundary():
    for path in sorted((DATA/"processed").glob("*.npy")):
        x=np.load(path)
        if x[0,0]<BOUNDS[2]-2*86400000 and x[-1,0]>BOUNDS[2]+2*MIN:
            break
    else:
        raise ValueError("No instrument spans the split boundary")
    def labels(a):
        return turn_labels(a[:,3],a[:,4],a[:,5],np.cumsum(np.r_[True,np.diff(a[:,0])!=MIN]),C["turn_label"])["y"]
    for day in ("2026-10-23","2026-10-24"):
        i=np.searchsorted(x[:,0],np.datetime64(day,"ms").astype(int))
        changed=x.copy()
        changed[i,4]*=.999
        changed[i+1,4]=min(changed[i+1,4],changed[i,4]-1e-5)
        np.testing.assert_array_equal(labels(x)[:i-3],labels(changed)[:i-3])
        np.testing.assert_array_equal(labels(x)[:i-3],labels(x[:i])[:i-3])
        print(path.stem,"boundary",day,"unchanged",i-3)


def replay(path):
    d=dict(np.load(D/"decision-test.npz"))
    syms=read(M/"derived-timeframes-manifest.json")["symbols"]
    idx=np.flatnonzero(((d["t"]+MIN)%(60*MIN)==0)&np.isfinite(d["features"]).all(1))
    assert len(idx)>0
    now=[0]
    with TestClient(create_app(db=path,clock=lambda:now[0])) as client:
        for i in idx[np.linspace(0,len(idx)-1,5,dtype=int)]:
            s=syms[d["sid"][i]]
            end=d["t"][i]
            now[0]=int(end)+MIN
            x=np.load(DATA/"processed"/(s+".npy"))
            x=x[(x[:,0]>=BOUNDS[2])&(x[:,0]<=end)]
            t=x[:,0].astype("int64")
            name="LOCAL"+str(i)
            r=client.post("/v1/history",json=history(t[:-64],x[:-64,1:],name))
            assert r.status_code==200
            row=client.post("/v1/windows",json=envelope(t[-64:],x[-64:,1:],name)).json()["items"][0]
            pred={(m["kind"],m["timeframe"]):m for m in row["results"]}
            probs=[]
            for key in [("direction","1m"),("turn","1m"),("direction","5m"),("direction","15m"),("direction","1h")]:
                probs.extend(pred[key]["probabilities"].values())
            probs.extend([0,0,0])
            np.testing.assert_allclose(probs,d["features"][i],rtol=0,atol=1e-12)
            assert pred["decision","1m"]["code"]==d["model"][i]
            print("Matched input and decision",s,int(end))


if __name__=="__main__":
    check_boundary()
    with tempfile.TemporaryDirectory() as td:
        replay(Path(td)/"test.sqlite")
