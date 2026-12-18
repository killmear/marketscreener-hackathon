import numpy as np
import pytest
import httpx
from fastapi.testclient import TestClient
from src.common import MIN, M, read
from src.showcase import series, envelope, history, START, demo
from src.service.unified import create_app
from src.service.history import History
from src.transport.outbox import Queue,key
from src.extended.aggregate import aggregate_arrays,model_series
from src.extended.online import OnlineAggregator
from src.extended.constants import CONFIG as C
from src.extended.turn import turn_labels
from src.extended.features import build_features,build_turn_features
from src.extended.train import align
from src.extended.prepare import one,BOUNDS
from src.extended.models import release
from src.extended.fusion import features_from_outputs


def test_turn_label_prefix():
    _,x=series(1500)
    def f(a):
        return turn_labels(a[:,2],a[:,3],a[:,4],np.zeros(len(a),int),C["turn_label"])["y"]
    y=f(x)
    for i in [68,200,549,552,900,1443]:
        altered=x.copy()
        altered[i:,1:5]=x[i-1,4]
        np.testing.assert_array_equal(y[:i-3],f(altered)[:i-3])
        np.testing.assert_array_equal(y[:i-3],f(x[:i])[:i-3])
    assert np.min(np.diff(np.flatnonzero(abs(y)==1)))>=4
    assert set(y[np.isfinite(y)])=={-1,0,1}


def test_split_before_label_and_gap():
    t,x=series(240)
    t=t-START+BOUNDS[1]-120*MIN
    a=one(t,x,4,"1m",0)
    b=one(t,x,4,"1m",1)
    assert a["t"].max()<BOUNDS[1] and b["t"].min()==BOUNDS[1]+63*MIN
    modified=x.copy()
    modified[120:,1:5]=88
    for k,v in one(t,modified,4,"1m",0).items():
        np.testing.assert_array_equal(a[k],v)
    t[180:]+=MIN
    assert one(t,x,4,"1m",1) is None


@pytest.mark.parametrize("tf,n",[("5m",5),("15m",15),("1h",60),("4h",240),("1D",1440)])
def test_exact_boundary_and_rd(tf,n):
    t,x=series(64*n)
    agg=OnlineAggregator(tfs=(tf,))
    agg.bootstrap("DEMO",zip(t[:-1],x[:-1]))
    assert agg.window("DEMO",tf)["state"]=="WARMUP"
    agg.ingest("DEMO",int(t[-1]),x[-1])
    win=agg.window("DEMO",tf)
    assert win["state"]=="READY" and win["closeTimestamp"]==int(t[-1])+MIN
    raw=aggregate_arrays(t,x,n)
    np.testing.assert_allclose(win["features"],model_series(raw,n)["x"],rtol=1e-12)
    for name,value in win["rd_ohlc_last"].items():
        assert value==raw[name][-1]


def test_backfill_and_restart(tmp_path):
    t,x=series(320)
    db=tmp_path/"history.sqlite"
    now=int(t[-1])+MIN
    h=History(db)
    idx=np.arange(len(t))!=10
    a=h.ingest("A",t[idx].tolist(),x[idx],now)
    assert a.window("A","5m")["state"]=="GAP"
    assert h.missing("A")==[[t[10],t[10]]]
    a=History(db).ingest("A",[int(t[10])],x[10:11],now,True)
    assert a.window("A","5m")["state"]=="READY"
    assert not h.missing("A")
    with pytest.raises(ValueError,match="CONFLICT"):
        h.ingest("A",[int(t[10])],x[11:12],now,True)
    with pytest.raises(ValueError):
        h.ingest("A",[now],x[:1],now,True)


def test_alignment_no_future_or_stale():
    t=np.array([3,4,5,9,14])*MIN
    h={"sid":np.array([0,0]),"t":np.array([0,10])*MIN}
    p=np.array([[.2,.6,.2],[.4,.4,.2]])
    v,age=align(t,np.zeros(5),h,p,5*MIN)
    np.testing.assert_allclose(age,[np.nan,0,1,np.nan,0],equal_nan=True)
    np.testing.assert_array_equal(v[4],p[1])
    f=features_from_outputs(p,p,{"5m":(p,np.array([4,5]))})
    assert np.isfinite(f[0,6]) and np.isnan(f[1,6])


def test_batch_online():
    t,x=series(200)
    w=x[np.arange(64)[None,:]+np.arange(100)[:,None]]
    for fn in (build_features,build_turn_features):
        np.testing.assert_array_equal(fn(w)[50],fn(w[50])[0])


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    with TestClient(create_app(db=tmp_path_factory.mktemp("v2")/"app.sqlite",
                               clock=lambda:START+64*MIN)) as c:
        yield c


@pytest.mark.parametrize("case",["no_time","bad_time","time_gap","missing_generated","future_generated",
                                 "negative_low","mixed","unclosed","nan","warmup","stale","wrong_columns"])
@pytest.mark.weights
def test_negative_api(case,api):
    t,x=series(64)
    if case=="stale":
        t-=10*MIN
    body=envelope(t,x,case)
    w=body["items"][0]
    if case=="no_time": del w["timestamps"]
    if case=="bad_time": w["timestamps"][1]=None
    if case=="time_gap": w["timestamps"][8]+=MIN
    if case=="missing_generated": del body["generatedAt"]
    if case=="future_generated": body["generatedAt"]+=1
    if case=="negative_low": w["features"][5][3]=-1
    if case=="mixed": w["pointSymbols"][10]="B"
    if case=="unclosed": w["closed"][3]=False
    if case=="nan": w["features"][1][1]="nan"
    if case=="warmup": w["state"]="WARMUP"
    if case=="wrong_columns": body["featureColumns"].reverse()
    r=api.post("/v1/windows",json=body)
    assert r.status_code in (200,422)
    result=r.json() if r.status_code==422 else r.json()["items"][0]
    assert result["status"]=="SKIPPED" and "results" not in result


@pytest.mark.weights
def test_no_rd_only(tmp_path):
    t,x=series(64)
    with TestClient(create_app(db=tmp_path/"backup.sqlite",clock=lambda:START+64*MIN,backup=True)) as c:
        a=c.post("/v1/windows",json=envelope(t,x,"A")).json()["items"][0]["results"]
        x[:,0]+=1000
        b=c.post("/predict",json=envelope(t,x,"B")).json()["items"][0]["results"]
        assert len(a)==len(b)==1 and "no_rd" in a[0]["modelVersion"]
        assert a[0]["probabilities"]==b[0]["probabilities"]
        assert c.post("/v1/history",json=history(t,x)).status_code==503


def test_unavailable(tmp_path):
    with TestClient(create_app(db=tmp_path/"e.sqlite",directory=tmp_path)) as c:
        assert c.get("/v1/ready").status_code==503
        assert c.post("/v1/windows",json=envelope(*series(64))).status_code==503


def message():
    m=dict(kind="direction",timeframe="1m",symbol="A",windowEndTimestamp=START,modelVersion="test")
    m["idempotencyKey"]=key(m)
    return m


@pytest.mark.parametrize("code,count",[(400,1),(401,1),(408,1),(425,1),(429,1),(503,3)])
def test_persistent_limit(tmp_path,code,count):
    calls=[]
    def send(m):
        calls.append(m)
        return code
    for _ in range(2):
        q=Queue(tmp_path/"out.sqlite",send)
        q.enqueue([message()])
        q.flush(lambda _:None)
        q.flush(lambda _:None)
    assert len(calls)==count
    assert q.counts()=={"rejected" if code<500 else "exhausted":1}


def test_recover_queued(tmp_path):
    path=tmp_path/"store.sqlite"
    Queue(path).enqueue([message()])
    calls=[]
    def send(m):
        calls.append(m)
        if len(calls)==1:
            raise httpx.ConnectError("simulated")
        return 201
    q=Queue(path,send)
    q.flush(lambda _:None)
    assert len(calls)==2 and q.counts()=={"sent":1}


@pytest.mark.weights
def test_full_path(tmp_path):
    assert set(demo(tmp_path/"demo.sqlite",12))=={"BUY","SELL","NO_SIGNAL"}


@pytest.mark.weights
def test_confidence_of_selected_class(api):
    r=api.post("/v1/windows",json=envelope(*series(64),"CONTROL")).json()["items"][0]
    assert r["status"]=="OK"
    for m in r["results"]:
        assert m["probabilities"][m["label"]]==m["confidence"]
        assert m["windowClosedAt"]==START+64*MIN
    assert len(api.app.state.engine.queue.receiver.rows())==3


def test_no_random_early_stopping():
    assert not C["hgb"]["early_stopping"]


@pytest.mark.weights
def test_trained_models_no_random_early_stopping():
    meta=read(M/"extended-models.json")
    assert all(not m["params"]["early_stopping"] for m in meta["models"].values())
