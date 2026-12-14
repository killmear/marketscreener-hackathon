import json
import sqlite3
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import numpy as np
import pytest
import httpx
from fastapi.testclient import TestClient
from src.common import M, ROOT, MIN, CFG, read
from src.demo import fixture
from src.infer import load_model, predict
from src.service.app import create_app
from src.transport.mock import Inbox, deliver, DeliveryError

NOW = 1790902810000


def client(path,**kwargs):
    return TestClient(create_app(db=path,clock=lambda:NOW,**kwargs))


def post(c,payload):
    return c.post("/predict",json=payload).json()["items"][0]


@pytest.mark.weights
def test_integration_restart(tmp_path):
    db=tmp_path/"a.sqlite"
    payload=read(ROOT/"fixtures/ready.json")
    with client(db) as c:
        assert c.get("/ready").status_code==c.get("/health").status_code==200
        r=post(c,payload)
        assert r["windowEndTimestamp"]==payload["items"][0]["timestamps"][-1]
        assert r["lastClose"]==payload["items"][0]["features"][-1][4]
        assert r["status"]=="OK" and r["schemaVersion"]=="direction.result.v1"
        assert r["modelVersion"]==CFG["version"] and sum(r["probabilities"].values())==pytest.approx(1)
        assert r["confidence"]==r["probabilities"][r["label"]]
        assert post(c,payload)["reason"]=="DUPLICATE"
    with client(db) as c:
        again=post(c,payload)
        assert again["reason"]=="DUPLICATE" and "direction" not in again
        assert r["processingId"]==again["processingId"]
    with closing(sqlite3.connect(db)) as sql:
        assert [json.loads(row[0]) for row in sql.execute("SELECT payload FROM inbox")]==[r]


def test_concurrent_insert(tmp_path):
    box=Inbox(tmp_path/"state")
    r=read(ROOT/"fixtures/result.json")["items"][0]
    with ThreadPoolExecutor(4) as pool:
        codes=list(pool.map(lambda _:deliver(r,box.receive),range(8)))
    assert codes.count(201)==1 and codes.count(200)==7


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    with client(tmp_path_factory.mktemp("db")/"state") as c:
        yield c


@pytest.mark.parametrize("kind",["WARMUP","BAD","stale","future","short","order","mixed","unclosed",
                         "gap","duplicate","end","start","count","ohlc","volume","missing","columns",
                         "tf","lookback","NaN","Inf","time","last_open"])
@pytest.mark.weights
def test_no_signal(kind,api):
    p=fixture(NOW-180000 if kind=="stale" else NOW,kind)
    w=p["items"][0]
    if kind in ("WARMUP","BAD"): w["state"]=kind
    if kind=="future": p["generatedAt"]+=1
    if kind=="short": w["features"].pop()
    if kind=="order": p["featureColumns"].reverse()
    if kind=="mixed": w["pointSymbols"][23]="OTHER"
    if kind=="unclosed": w["closed"][-1]=False
    if kind=="gap": w["timestamps"][25]+=2*MIN
    if kind=="duplicate": w["timestamps"][10]=w["timestamps"][9]
    if kind=="end": w["windowEndTimestamp"]+=MIN
    if kind=="start": w["windowStartTimestamp"]-=MIN
    if kind=="count": w["pointCount"]=63
    if kind=="ohlc": w["features"][10][2]=0
    if kind=="volume": w["features"][20][5]=-1
    if kind=="missing": del w["timestamps"]
    if kind=="columns": w["features"][-1].pop()
    if kind=="tf": p["timeframe"]="5m"
    if kind=="lookback": p["lookbackSteps"]=65
    if kind in ("NaN","Inf"):
        w["features"][0][0]=float(kind)
        r=api.post("/predict",content=json.dumps(p),headers={"Content-Type":"application/json"}).json()["items"][0]
    else:
        if kind=="time": w["timestamps"][2]=None
        if kind=="last_open": p["generatedAt"]=w["windowEndTimestamp"]+MIN-1
        r=post(api,p)
    assert r["status"]=="SKIPPED" and r["reason"] and "direction" not in r


def test_empty(api):
    assert api.post("/predict",json={**fixture(NOW),"items":[]}).status_code==422


def test_missing_model(tmp_path):
    with client(tmp_path/"state",directory=tmp_path) as c:
        assert c.get("/ready").status_code==503
        assert post(c,fixture(NOW))["reason"]=="MISSING_RELEASE"


@pytest.mark.weights
def test_invalid_schema(tmp_path):
    for name in ["model-manifest.json","feature-schema.json","label-definition.json"]:
        shutil.copy(M/name,tmp_path/name)
    (tmp_path/"feature-schema.json").write_text("{}")
    with client(tmp_path/"state",manifest=tmp_path) as c:
        assert post(c,fixture(NOW))["reason"]=="INCOMPATIBLE_RELEASE"


@pytest.mark.weights
def test_reproducibility():
    x=fixture(NOW)["items"][0]["features"]
    expected=read(ROOT/"fixtures/result.json")["items"][0]
    for _ in range(2):
        r=predict(load_model(),x)
        assert r["direction"]==expected["direction"]
        assert r["probabilities"]==pytest.approx(expected["probabilities"],abs=1e-10)


@pytest.mark.parametrize("code,count",[(400,1),(401,1),(429,1),(503,3),(504,3)])
def test_retry_limit(code,count):
    calls=[]
    def handler(req):
        calls.append(req)
        return httpx.Response(code)
    with pytest.raises(DeliveryError):
        deliver({},handler,lambda _:None)
    assert len(calls)==count


def test_reconnect():
    calls=[]
    def handler(req):
        calls.append(req)
        if len(calls)==1: raise httpx.ConnectError("simulated")
        return httpx.Response(201)
    assert deliver({},handler,lambda _:None)==201 and len(calls)==2


@pytest.mark.weights
def test_transport_failure(tmp_path):
    with client(tmp_path/"state",handler=lambda r:httpx.Response(403)) as c:
        r=post(c,fixture(NOW))
        assert r["reason"]=="DELIVERY_FAILED" and "direction" not in r
