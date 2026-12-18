import hashlib
import json
import sqlite3

import joblib
import numpy as np

from core import CLASSES, COLUMNS, LOOKBACK, MINUTE, SCHEMA, features, valid_bars


class Receiver:
    """SQLite mock receiver. The primary key also handles concurrent retries."""

    def __init__(self, path):
        self.path = path
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")

    def publish(self, event):
        with sqlite3.connect(self.path) as db:
            result = db.execute("INSERT INTO events VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                                (event["id"], json.dumps(event)))
            return result.rowcount == 1


class Inference:
    def __init__(self, artifact, receiver, max_age_ms=120_000):
        bundle = joblib.load(artifact)
        if bundle["schema"] != SCHEMA or set(bundle["model"].classes_) != set(CLASSES):
            raise ValueError("incompatible artifact")
        self.bundle = bundle
        self.receiver = receiver
        self.max_age_ms = max_age_ms

    def process(self, envelope, now):
        if (envelope.get("timeframe") != "1m" or envelope.get("lookbackSteps") != LOOKBACK
                or envelope.get("featureColumns") != COLUMNS
                or type(envelope.get("generatedAt")) is not int
                or envelope["generatedAt"] > now or not isinstance(envelope.get("items"), list)):
            return [{"status": "INVALID_ENVELOPE"}]
        return [self.process_item(item, envelope["generatedAt"], now) for item in envelope["items"]]

    def process_item(self, item, generated, now):
        if not isinstance(item, dict):
            return {"status": "INVALID"}
        symbol = item.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip():
            return {"status": "INVALID"}
        if item.get("state") != "READY":
            return {"symbol": symbol, "status": "NOT_READY"}
        try:
            raw = item["features"]
            if any(type(value) not in (int, float) for row in raw for value in row):
                return {"status": "INVALID"}
            window = np.array(raw, dtype=float)
            times = item["timestamps"]
            start, end = item["windowStartTimestamp"], item["windowEndTimestamp"]
        except (KeyError, TypeError, ValueError, OverflowError):
            return {"status": "INVALID"}
        if (window.shape != (LOOKBACK, len(COLUMNS)) or not valid_bars(window)
                or item.get("pointCount") != LOOKBACK or not isinstance(times, list)
                or len(times) != LOOKBACK or any(type(ts) is not int or ts <= 0 or ts % MINUTE for ts in times)
                or times[0] != start or times[-1] != end or end > generated):
            return {"status": "INVALID"}
        if any(b - a != MINUTE for a, b in zip(times, times[1:])):
            return {"status": "GAP"}
        if now - end > self.max_age_ms:
            return {"status": "STALE"}
        model = self.bundle["model"]
        probabilities = model.predict_proba(features(window)[None, self.bundle.get("feature_indices", slice(None))])[0]
        index = int(np.argmax(probabilities))
        version = self.bundle["version"]
        identity = hashlib.sha256(json.dumps([symbol, "1m", end, version]).encode()).hexdigest()
        event = dict(id=identity, symbol=symbol, timeframe="1m", status="OK", schemaVersion=SCHEMA,
                     windowEndTimestamp=end, createdAt=now, model_version=version,
                     direction=CLASSES[int(model.classes_[index])], confidence=float(probabilities[index]),
                     probabilities={CLASSES[int(cls)]: float(p) for cls, p in zip(model.classes_, probabilities)})
        if self.receiver.publish(event):
            return event
        return {"status": "DUPLICATE", "id": identity}
