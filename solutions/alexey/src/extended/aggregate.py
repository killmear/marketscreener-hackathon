"""Offline aggregator 1m -> 5m/15m/1h/4h/1D (Part 2). The 1m cache is never modified.

Rules (identical to src/data/online_aggregator.py):
  * UTC-aligned buckets: bucket_open = floor(ts / tf) * tf (1D starts 00:00 UTC, 4h at 00/04/08/...)
  * OHLCV: open of first minute, max high, min low, close of last minute, sum volume
  * RD-OHLC: rd_open first, rd_high max, rd_low min, rd_close last of the minute rd_value inside the bucket
  * bar close time = bucket_open + tf; available time = close time (the last 1m bar closes then)
  * expected minute bars = tf minutes; complete = all expected minutes present. Incomplete bars are kept in the
    derived dataset with complete=false and n_minutes, but they are never used as model input and they break the
    model segment (no synthetic candles, no filling).
  * model columns: rd_value := rd_close, open, high, low, close, volume ([64][6] contract shape per TF)
"""
from __future__ import annotations

import numpy as np
from .constants import MINUTE_MS, TF_MINUTES
AGG_VERSION = "agg-v1"
DERIVED_COLUMNS = ["bucket_open_ts", "close_ts", "available_ts", "rd_open", "rd_high", "rd_low", "rd_close", "open", "high", "low", "close", "volume", "n_minutes", "expected_minutes", "complete"]


def aggregate_arrays(ts: np.ndarray, x: np.ndarray, tf_min: int) -> dict:
    """ts: (T,) minute open times, x: (T,6) rd,o,h,l,c,v sorted by ts, unique."""
    tf_ms = tf_min * MINUTE_MS
    if len(ts) == 0:
        z = np.zeros(0)
        return {k: z for k in DERIVED_COLUMNS}
    b = (ts // tf_ms) * tf_ms
    starts = np.flatnonzero(np.concatenate([[True], b[1:] != b[:-1]]))
    ends = np.concatenate([starts[1:], [len(ts)]]) - 1
    rd, o, h, l, c, v = (x[:, i] for i in range(6))
    out = {
        "bucket_open_ts": b[starts],
        "rd_open": rd[starts], "rd_high": np.maximum.reduceat(rd, starts), "rd_low": np.minimum.reduceat(rd, starts), "rd_close": rd[ends],
        "open": o[starts], "high": np.maximum.reduceat(h, starts), "low": np.minimum.reduceat(l, starts), "close": c[ends],
        "volume": np.add.reduceat(v, starts), "n_minutes": (ends - starts + 1).astype(np.int32),
    }
    out["close_ts"] = out["bucket_open_ts"] + tf_ms
    out["available_ts"] = out["close_ts"]
    out["expected_minutes"] = np.full(len(starts), tf_min, dtype=np.int32)
    out["complete"] = out["n_minutes"] == tf_min
    return out


def model_series(agg: dict, tf_min: int) -> dict:
    """Complete bars only, model column order, segment id breaking at missing/incomplete buckets."""
    m = agg["complete"].astype(bool)
    ts = agg["bucket_open_ts"][m]
    x = np.stack([agg["rd_close"][m], agg["open"][m], agg["high"][m], agg["low"][m], agg["close"][m], agg["volume"][m]], axis=1)
    brk = np.concatenate([[0], (np.diff(ts) != tf_min * MINUTE_MS).astype(np.int32)]) if len(ts) else np.zeros(0, np.int32)
    return {"ts": ts, "x": x, "seg": np.cumsum(brk).astype(np.int32)}
