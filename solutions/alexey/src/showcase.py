"""Replay synthetic input only, from candles through all loaded estimators to the local receiver."""
import os
os.environ["OMP_NUM_THREADS"]="1"
from collections import Counter
import tempfile
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from src.common import MIN,COLS
from src.service.unified import create_app

START=1790812800000
SYMBOL="SYNTH"


def series(n,seed=31):
    rng=np.random.default_rng(seed)
    c=100*np.exp(np.cumsum(rng.normal(0,.001,n)))
    o=np.r_[c[0],c[:-1]]
    h=np.maximum(c,o)*(1+abs(rng.normal(0,.0005,n)))
    l=np.minimum(c,o)*(1-abs(rng.normal(0,.0005,n)))
    v=abs(rng.normal(1000,300,n))
    rd=np.cumsum(rng.normal(0,.1,n))
    return START+MIN*np.arange(n),np.column_stack([rd,o,h,l,c,v])


def history(t,x,symbol=SYMBOL):
    return dict(symbol=symbol,points=[dict(symbol=symbol,timestamp=int(ts),closed=True,values=row.tolist())
                                      for ts,row in zip(t,x)])


def envelope(t,x,symbol=SYMBOL):
    return dict(timeframe="1m",lookbackSteps=64,featureColumns=COLS.copy(),generatedAt=int(t[-1])+MIN,
                items=[dict(symbol=symbol,state="READY",reason=None,pointCount=64,
                            windowStartTimestamp=int(t[0]),windowEndTimestamp=int(t[-1]),
                            timestamps=t.tolist(),pointSymbols=[symbol]*64,closed=[True]*64,features=x.tolist())])


def demo(path,limit=60):
    n=64*60
    t,x=series(n+limit)
    clock=[int(t[n])]
    def app():
        return create_app(db=path,clock=lambda:clock[0])
    with TestClient(app()) as c:
        print("Readiness",c.get("/v1/ready").json())
        data=c.post("/v1/history",json=history(t[:n-64],x[:n-64]))
        assert data.status_code==200,data.text
        print("Before final 64 minutes",data.json()["windows"])
        counts=Counter()
        for i in range(n,n+limit):
            clock[0]=int(t[i])
            payload=envelope(t[i-64:i],x[i-64:i])
            result=c.post("/v1/windows",json=payload).json()["items"][0]
            assert result["status"]=="OK",result
            if i==n:
                print("Closed TFs",result["timeframes"])
                assert len(result["results"])==9
            dec=next(m for m in result["results"] if m["kind"]=="decision")
            counts[dec["label"]]+=1
            if counts[dec["label"]]==1:
                print("First",dec["label"],"at",dec["windowClosedAt"],"confidence",round(dec["confidence"],4))
        print("Decision counts",dict(counts))
        before=c.get("/metrics").json()["delivery"]
        print("Delivery",before)
    with TestClient(app()) as c:
        repeat=c.post("/v1/windows",json=payload).json()["items"][0]
        assert repeat["reason"]=="DUPLICATE"
        assert c.get("/metrics").json()["delivery"]==before
        print("After restart",repeat["reason"])
    return counts


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as td:
        demo(Path(td)/"demo.sqlite")
