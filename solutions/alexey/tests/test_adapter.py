import csv
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from deployment.check_adapter import NOW, packet
from src.common import COLS, MIN
from src.demo import fixture
from src.service.adapter import Incoming, normalize, WARMUP
from src.service.rd_audit import compare, observe
from src.service.unified import create_app

parse = TypeAdapter(Incoming).validate_python


def decode(data, now=NOW):
    batch = parse(data)
    return normalize(batch, batch.items[0], "test", now, 90000)


def test_same_window():
    ds, old = decode(packet())[0], decode(fixture(NOW))[0]
    assert ds == old
    assert ds.timestamps[-1] - ds.timestamps[0] == 63 * MIN


@pytest.mark.parametrize("delta,expected", [(0, None), (1, "STALE")])
def test_ds_deadline(delta, expected):
    data = packet()
    now = data["items"][0]["windowEndTimestamp"] + 15 * MIN + delta
    _, skip, _ = decode(data, now)
    assert (skip and skip["reason"]) == expected
    assert decode(fixture(NOW), now)[1]["reason"] == "STALE"


@pytest.mark.parametrize("reason", sorted(WARMUP))
def test_warmup(reason):
    b = packet()
    b["items"] = [dict(symbol="TEST", state="WARMUP", reason=reason, features=[])]
    w, skip, _ = decode(b)
    assert w is None and skip["reason"] == "WARMUP" and skip["sourceReason"] == reason


@pytest.mark.parametrize("change,code", [
    ({"pointsCollected": 63}, "SHAPE"), ({"expectedPoints": 65}, "SHAPE"),
    ({"pointsCollected": "64"}, "INVALID_DATA"), ({"closed": []}, "INVALID_DATA"),
    ({"windowStartTimestamp": MIN}, "GAP_OR_DUPLICATE"), ({"reason": "gap_detected"}, "INVALID_DATA"),
    ({"state": "WARMUP", "reason": "other"}, "INVALID_DATA"),
    ({"features": [[0]*6]*63}, "SHAPE"), ({"features": [[0]*5]*64}, "SHAPE"),
    ({"features": [[1, 3, 1, 1, 3, 0]]*64}, "INVALID_DATA"),
    ({"features": [[float("nan")]*6]*64}, "INVALID_DATA"),
])
def test_bad_row(change, code):
    b = packet()
    b["items"][0].update(change)
    assert decode(b)[1]["reason"] == code


def test_future_and_unclosed():
    b = packet()
    assert decode(b, NOW-1)[1]["reason"] == "UNCLOSED_OR_FUTURE"
    b["generatedAt"] = b["items"][0]["windowEndTimestamp"] + MIN - 1
    assert decode(b)[1]["reason"] == "UNCLOSED_OR_FUTURE"


def test_first_observation_and_csv(tmp_path):
    db = tmp_path/"audit.sqlite"
    w = decode(packet())[0]
    assert observe(db, w, NOW) is None
    assert observe(db, w, NOW+1) is None
    w.features[0][0] += 1
    assert observe(db, w, NOW+2) == "RD_CHANGED"
    w.features[1][5] += 2
    assert observe(db, w, NOW+3) == "RD_OHLCV_CHANGED"
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*),max(seen_ms) FROM ds_first").fetchone() == (64, NOW)
    archive = tmp_path/"daily.csv"
    with archive.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["symbol", "timestamp", *COLS])
        writer.writerows([w.symbol, t, *x] for t, x in zip(w.timestamps, w.features))
        writer.writerow(["OTHER", w.timestamps[0], *w.features[0]])
    assert compare(db, archive) == dict(matched=64, missing_in_journal=1, rd_changed=1, ohlcv_changed=1)


@pytest.mark.parametrize("url", ["/predict", "/v1/windows"])
def test_bad_contract(tmp_path, url):
    with TestClient(create_app(db=tmp_path/"test.sqlite", clock=lambda: NOW)) as client:
        for version in (None, "future", ""):
            b = packet()
            b["contractVersion"] = version
            assert client.post(url, json=b).status_code == 422


@pytest.mark.weights
@pytest.mark.parametrize("url", ["/predict", "/v1/windows"])
def test_mixed_batch_restart(tmp_path, url):
    path = tmp_path/"test.sqlite"
    b = packet()
    b["items"].insert(0, dict(symbol="DEMO2", state="WARMUP", reason="stale_data"))
    b["items"].append(dict(b["items"][1], symbol="BAD", pointsCollected=15))
    with TestClient(create_app(db=path, clock=lambda: NOW)) as client:
        warm, ready, bad = client.post(url, json=b).json()["items"]
        assert warm["sourceReason"] == "stale_data" and warm["status"] == "SKIPPED"
        assert bad["reason"] == "SHAPE"
        assert ready["status"] == "OK"
        if url == "/v1/windows":
            assert client.get("/metrics").json()["requests"]["warmup_stale_data"] == 1
            assert {"direction", "turn", "decision"} <= {r["kind"] for r in ready["results"]}
        assert client.post(url, json=dict(b, items=[])).json()["items"] == []
    with TestClient(create_app(db=path, clock=lambda: NOW)) as client:
        assert client.post(url, json=fixture(NOW)).json()["items"][0]["reason"] == "DUPLICATE"
        revised = packet()
        revised["items"][0]["features"][0][0] += 1
        assert client.post(url, json=revised).json()["items"][0]["reason"] == "RD_CHANGED"
