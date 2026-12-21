"""Передача направления и действий Decision двум локальным HTTP-приёмникам."""
from contextlib import closing, contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

import requests

from ms_engine import CONTRACT, MIN, ROOT, STATE, valid_symbol
from ms_service import Handler as InferenceHandler, Runtime
from ms_stack import Stack


DIRECTION_FIELDS = (
    "status", "input_contract", "output_contract", "model_version", "feature_schema_version",
    "processing_id", "symbol", "timeframe", "windowEndTimestamp", "windowCloseTimestamp",
    "receivedAt", "createdAt", "predicted_turn_state", "state_probabilities",
)


def direction_message(result):
    """Направление из профиля stack отправляется независимо от виртуальной сделки."""
    if result.get("status") != "OK":
        return None
    return {key: result[key] for key in DIRECTION_FIELDS}


def valid_direction(data):
    if not isinstance(data, dict) or set(data) != set(DIRECTION_FIELDS):
        return False
    if (data["status"] != "OK" or data["timeframe"] != "1m"
            or data["input_contract"] != CONTRACT or data["output_contract"] != "ms-mock-v1"
            or data["model_version"] != Stack.version or data["feature_schema_version"] != Stack.schema
            or not valid_symbol(data["symbol"]) or data["predicted_turn_state"] not in STATE):
        return False
    end, close = data["windowEndTimestamp"], data["windowCloseTimestamp"]
    received, created = data["receivedAt"], data["createdAt"]
    if (any(type(t) is not int for t in (end, close, received, created))
            or end <= 0 or end % MIN or close != end + MIN
            or not close <= received <= end + 15 * MIN or created < received):
        return False
    key = f"{data['symbol']}|1m|{end}|{data['model_version']}"
    if data["processing_id"] != hashlib.sha256(key.encode()).hexdigest():
        return False
    scores = data["state_probabilities"]
    return (isinstance(scores, dict) and set(scores) == set(STATE)
            and all(type(p) in (float, int) and 0 <= p <= 1 for p in scores.values())
            and math.isclose(sum(scores.values()), 1, abs_tol=1e-6, rel_tol=0))


def message(result):
    if result.get("status") != "OK" or not result.get("signal"):
        return None
    if (result["decision"] != result["signal"] or
            {"SELL": -1, "BUY": 1}.get(result["signal"]) != result["paperSide"]):
        raise ValueError("Несогласованное действие")
    fields = ("processing_id", "model_version", "symbol", "windowEndTimestamp", "signal")
    return {key: result[key] for key in fields}


@contextmanager
def local_server(handler, runtime=None):
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        server.rt = runtime
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(timeout=3)


@contextmanager
def receiver(path, lose_ack=False, *, channel="signal"):
    """Тестовый приёмник сохраняет сообщение до отправки подтверждения."""
    route = f"/test/{channel}"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS received (id TEXT PRIMARY KEY, body TEXT NOT NULL)")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != route:
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError
                data = json.loads(self.rfile.read(size))
                if channel == "direction":
                    if not valid_direction(data):
                        raise ValueError
                elif (not isinstance(data, dict) or data.get("signal") not in ("BUY", "SELL")
                      or not data.get("processing_id")):
                    raise ValueError
                ident = data["processing_id"]
                body = json.dumps(data, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError):
                self.send_error(400)
                return
            try:
                with closing(sqlite3.connect(path, timeout=0)) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    row = db.execute("SELECT body FROM received WHERE id=?", (ident,)).fetchone()
                    if row is None:
                        db.execute("INSERT INTO received VALUES (?,?)", (ident, body))
                        code = 201
                    else:
                        code = 200 if row[0] == body else 409
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
                self.send_error(503)
                return
            if lose_ack and code == 201:
                self.close_connection = True
                return
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.end_headers()

    with local_server(Handler) as url:
        yield url + route


requires_release = unittest.skipUnless(
    all((ROOT / "artifacts" / name).is_file() for name in
        ("dec20.joblib", "decision.joblib", "tf.joblib", "release.json")),
    "Требуются локальные веса V1, Decision, старших интервалов и release.json",
)


@requires_release
class DirectionDelivery(unittest.TestCase):
    def test_direction_without_decision(self):
        fixture = json.loads((ROOT / "examples.json").read_bytes())
        env = fixture["input"]
        item = env["items"][0]
        item["features"] = [[0., 100., 101., 99., 100., 10.] for _ in range(64)]
        env["items"] = [item]
        stamp = item["windowEndTimestamp"] + MIN
        with tempfile.TemporaryDirectory() as home, requests.Session() as session:
            session.trust_env = False
            state = Path(home) / "model"
            path = Path(home) / "direction.sqlite"
            with closing(Runtime(ROOT / "artifacts", state, "decision")) as decision:
                self.assertTrue(decision.ready, decision.error)
                action = decision.predict(env, item, stamp)
                self.assertEqual(action["decision"], "NO_SIGNAL")
                self.assertIsNone(message(action))

            with closing(Runtime(ROOT / "artifacts", state, "stack")) as rt:
                self.assertTrue(rt.ready, rt.error)
                with local_server(InferenceHandler, rt) as source, patch(
                        "ms_service.time.time_ns", return_value=stamp * 1_000_000):
                    def infer(route, data):
                        reply = session.post(source + route, json=data, timeout=10, allow_redirects=False)
                        self.assertEqual(reply.status_code, 200)
                        return reply.json()[0]

                    result = infer("/predict", env)
                    self.assertEqual(result["status"], "OK")
                    self.assertEqual(result["paperSide"], 0)
                    self.assertEqual(result["symbol"], item["symbol"])
                    self.assertEqual(result["windowEndTimestamp"], item["windowEndTimestamp"])
                    self.assertEqual(result["windowCloseTimestamp"], stamp)
                    self.assertEqual(result["predicted_turn_state"], action["predicted_turn_state"])
                    self.assertEqual(result["state_probabilities"], action["state_probabilities"])
                    payload = direction_message(result)
                    repeat = infer("/predict", env)
                    self.assertEqual(repeat["status"], "DUPLICATE")
                    self.assertIsNone(direction_message(repeat))
                    key = {k: item[k] for k in ("symbol", "windowEndTimestamp")}
                    saved = infer("/result", key)
                    self.assertEqual(saved["status"], "STORED")
                    self.assertEqual(direction_message(saved["result"]), payload)

            with receiver(path, channel="direction") as url, closing(sqlite3.connect(path)) as db:
                def send(data):
                    return session.post(url, json=data, timeout=3, allow_redirects=False).status_code

                db.execute("BEGIN IMMEDIATE")
                self.assertEqual(send(payload), 503)
                self.assertEqual(db.execute("SELECT count(*) FROM received").fetchone()[0], 0)
                db.rollback()
                self.assertEqual(send(direction_message(saved["result"])), 201)
                self.assertEqual(send(payload), 200)
                changed = dict(payload, state_probabilities=dict(zip(STATE, [.1, .6, .3])))
                self.assertEqual(send(changed), 409)
                rows = db.execute("SELECT body FROM received").fetchall()
                self.assertEqual([json.loads(r[0]) for r in rows], [payload])

    def test_reject_invalid_direction(self):
        fixture = json.loads((ROOT / "examples.json").read_bytes())
        env = fixture["input"]
        item = env["items"][0]
        stamp = fixture["success"]["receivedAt"]
        with tempfile.TemporaryDirectory() as home, requests.Session() as session:
            session.trust_env = False
            path = Path(home) / "direction.sqlite"
            with closing(Runtime(ROOT / "artifacts", Path(home) / "model", "stack")) as rt:
                self.assertTrue(rt.ready, rt.error)
                for bad, now in [(dict(item, state="WARMUP"), stamp), (item, stamp + 15 * MIN)]:
                    self.assertIsNone(direction_message(rt.predict(env, bad, now)))
                payload = direction_message(rt.predict(env, item, stamp))
            with receiver(path, channel="direction") as url, closing(sqlite3.connect(path)) as db:
                malformed = [
                    dict(status="STALE"), dict(timeframe="5m"), dict(symbol=""),
                    dict(input_contract="unknown"), dict(output_contract="ms-decision-result-v1"),
                    dict(model_version="unknown"), dict(feature_schema_version="unknown"),
                    dict(processing_id="other"), dict(windowEndTimestamp=stamp),
                    dict(windowCloseTimestamp=stamp + MIN), dict(receivedAt=stamp - 1),
                    dict(createdAt=stamp - 1), dict(predicted_turn_state="BUY"),
                    dict(state_probabilities={"BUY_HOLD": 1}),
                    dict(state_probabilities=dict(zip(STATE, [0., .1, .1]))),
                    dict(state_probabilities=dict(zip(STATE, [1., -.1, .1]))),
                    dict(state_probabilities=dict(zip(STATE, [False, 1., 0.]))),
                ]
                for change in malformed:
                    with self.subTest(change=change):
                        response = session.post(url, json=dict(payload, **change), timeout=3,
                                                allow_redirects=False)
                        self.assertEqual(response.status_code, 400)
                self.assertEqual(db.execute("SELECT count(*) FROM received").fetchone()[0], 0)


class LocalDelivery(unittest.TestCase):
    def test_skip_and_inconsistent_decision(self):
        for result in [{"status": "OK", "signal": None}, {"status": "DUPLICATE"},
                       {"status": "LOW_LIQUIDITY"}]:
            self.assertIsNone(message(result))
        with self.assertRaises(ValueError):
            message(dict(status="OK", signal="BUY", decision="SELL", paperSide=-1))

    def test_retry_after_storage_busy(self):
        payload = dict(processing_id="demo-1", model_version="demo", symbol="DEMO",
                       windowEndTimestamp=60000, signal="BUY")
        with tempfile.TemporaryDirectory() as home, requests.Session() as session:
            session.trust_env = False
            path = Path(home) / "receiver.sqlite"
            with receiver(path) as url, closing(sqlite3.connect(path)) as locker:
                def send():
                    return session.post(url, json=payload, timeout=3, allow_redirects=False).status_code
                locker.execute("BEGIN IMMEDIATE")
                self.assertEqual(send(), 503)
                self.assertEqual(locker.execute("SELECT count(*) FROM received").fetchone()[0], 0)
                locker.rollback()
                self.assertEqual(send(), 201)
                self.assertEqual(send(), 200)
                rows = locker.execute("SELECT body FROM received").fetchall()
                self.assertEqual([json.loads(r[0]) for r in rows], [payload])

    @requires_release
    def test_recover_after_lost_ack(self):
        fixture = json.loads((ROOT / "examples.json").read_bytes())
        env = fixture["input"]
        item = env["items"][0]
        stamp = fixture["success"]["receivedAt"]
        with tempfile.TemporaryDirectory() as home, requests.Session() as session:
            session.trust_env = False
            state = Path(home) / "model"
            path = Path(home) / "receiver.sqlite"
            with closing(Runtime(ROOT / "artifacts", state, "decision")) as rt:
                self.assertTrue(rt.ready)
                result = rt.predict(env, item, stamp)
                payload = message(result)
                self.assertIsNotNone(payload)
                self.assertEqual(payload["signal"], "SELL")
                with receiver(path, lose_ack=True) as url:
                    with self.assertRaises(requests.ConnectionError):
                        session.post(url, json=payload, timeout=3, allow_redirects=False)
            with closing(Runtime(ROOT / "artifacts", state, "decision")) as rt:
                saved = rt.stored_result(item["symbol"], item["windowEndTimestamp"])["result"]
                self.assertEqual(message(saved), payload)
                self.assertEqual(rt.predict(env, item, stamp)["status"], "DUPLICATE")
                with receiver(path) as url:
                    def post(value):
                        return session.post(url, json=value, timeout=3, allow_redirects=False).status_code
                    self.assertEqual(post(message(saved)), 200)
                    self.assertEqual(post(dict(payload, signal="BUY")), 409)
                    self.assertEqual(post(dict(payload, signal=None)), 400)
            with closing(sqlite3.connect(path)) as db:
                rows = db.execute("SELECT body FROM received").fetchall()
                self.assertEqual([json.loads(r[0]) for r in rows], [payload])


if __name__ == "__main__":
    unittest.main()
