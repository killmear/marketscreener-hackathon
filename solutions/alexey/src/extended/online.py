"""Causal online aggregator of CLOSED 1m bars into 5m/15m/1h/4h/1D (same rules as src/extended/aggregate.py).

* ingest() accepts closed 1m bars (ts = bar open, ms UTC) per symbol, in any batch size. Re-sent identical bars are
  ignored (idempotent); a re-sent bar with different values is rejected and logged as a conflict; out-of-order
  bars older than the last accepted one are rejected (no silent rewrite of history).
* A TF bucket is emitted only when it is closed: its last closed minute arrived, a later bucket started, or close_due(now)
  is called with now >= bucket_close + grace. Bars with missing minutes are emitted with complete=False and
  break the model window (no synthetic candles).
* window(symbol, tf) returns READY only when the last 64 TF bars are complete and contiguous; otherwise WARMUP
  (not enough history) or GAP (missing/incomplete bar inside the window).
* State (1m tail + partial buckets + finished TF bars) is persisted atomically to JSON and restored on restart.
* Gaps in 1m input are reported by missing_ranges() so the caller can backfill from history (HistoryProvider).
"""
from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path

import numpy as np

from .constants import LOOKBACK, MINUTE_MS, TF_MINUTES

STATE_VERSION = "online-agg-state-v2"
KEEP_TF_BARS = LOOKBACK + 16


class OnlineAggregator:
    def __init__(self, tfs=("5m", "15m", "1h", "4h", "1D"), state_path: str | Path | None = None, grace_ms: int = 0):
        self.tfs = list(tfs)
        self.state_path = Path(state_path) if state_path else None
        self.grace_ms = grace_ms
        self.last_ts: dict[str, int] = {}
        self.last_bar: dict[str, list] = {}
        self.partial: dict[str, dict[str, dict]] = {}   # symbol -> tf -> accumulating bucket
        self.bars: dict[str, dict[str, deque]] = {}     # symbol -> tf -> finished bars (dict)
        self.minutes: dict[str, deque] = {}             # symbol -> recent 1m (ts, row) for gap reports
        self.conflicts = 0
        self.rejected_out_of_order = 0
        if self.state_path and self.state_path.exists():
            self.load()

    # ---------- ingestion ----------
    def ingest(self, symbol: str, ts: int, row) -> list[dict]:
        """row = [rd, o, h, l, c, v]. Returns list of TF bars that closed because of this bar."""
        ts = int(ts)
        row = [float(v) for v in row]
        if ts % MINUTE_MS:
            raise ValueError("timestamp not on minute grid")
        if not np.all(np.isfinite(row)):
            raise ValueError("non-finite values")
        last = self.last_ts.get(symbol)
        if last is not None:
            if ts == last:
                if self.last_bar[symbol] != row:
                    self.conflicts += 1
                return []
            if ts < last:
                self.rejected_out_of_order += 1
                return []
        emitted = []
        for tf in self.tfs:
            tf_ms = TF_MINUTES[tf] * MINUTE_MS
            b = (ts // tf_ms) * tf_ms
            cur = self.partial.setdefault(symbol, {}).get(tf)
            if cur is not None and cur["bucket_open_ts"] != b:
                emitted.append(self._finish(symbol, tf, cur))
                cur = None
            if cur is None:
                cur = {"bucket_open_ts": b, "rd_open": row[0], "rd_high": row[0], "rd_low": row[0], "rd_close": row[0],
                       "open": row[1], "high": row[2], "low": row[3], "close": row[4], "volume": row[5], "n_minutes": 0}
            else:
                cur["rd_high"], cur["rd_low"], cur["rd_close"] = max(cur["rd_high"], row[0]), min(cur["rd_low"], row[0]), row[0]
                cur["high"], cur["low"], cur["close"] = max(cur["high"], row[2]), min(cur["low"], row[3]), row[4]
                cur["volume"] += row[5]
            cur["n_minutes"] += 1
            self.partial[symbol][tf] = cur
            if ts + MINUTE_MS == b + tf_ms and self.grace_ms == 0:
                emitted.append(self._finish(symbol,tf,cur))
                del self.partial[symbol][tf]
        self.last_ts[symbol] = ts
        self.last_bar[symbol] = row
        self.minutes.setdefault(symbol, deque(maxlen=LOOKBACK * 2)).append(ts)
        return emitted

    def close_due(self, now_ms: int) -> list[dict]:
        """Close buckets whose end (+grace) has passed even if no later minute arrived (e.g. symbol went quiet)."""
        out = []
        for sym, d in self.partial.items():
            for tf in list(d):
                cur = d[tf]
                end = cur["bucket_open_ts"] + TF_MINUTES[tf] * MINUTE_MS
                if now_ms >= end + self.grace_ms:
                    out.append(self._finish(sym, tf, cur))
                    del d[tf]
        return out

    def _finish(self, symbol, tf, cur) -> dict:
        tf_min = TF_MINUTES[tf]
        bar = dict(cur)
        bar.update(symbol=symbol, tf=tf, close_ts=cur["bucket_open_ts"] + tf_min * MINUTE_MS, expected_minutes=tf_min,
                   complete=cur["n_minutes"] == tf_min)
        bar["available_ts"] = bar["close_ts"]
        self.bars.setdefault(symbol, {}).setdefault(tf, deque(maxlen=KEEP_TF_BARS)).append(bar)
        return bar

    # ---------- windows ----------
    def window(self, symbol: str, tf: str) -> dict:
        bars = list(self.bars.get(symbol, {}).get(tf, []))
        tf_ms = TF_MINUTES[tf] * MINUTE_MS
        if len(bars) < LOOKBACK:
            return {"state": "WARMUP", "reason": f"{len(bars)}/{LOOKBACK} closed {tf} bars", "points": len(bars)}
        w = bars[-LOOKBACK:]
        ts = np.array([b["bucket_open_ts"] for b in w])
        if not all(b["complete"] for b in w):
            return {"state": "GAP", "reason": "incomplete bar inside window", "points": LOOKBACK}
        if np.any(np.diff(ts) != tf_ms):
            return {"state": "GAP", "reason": "missing bar inside window", "points": LOOKBACK}
        feats = np.array([[b["rd_close"], b["open"], b["high"], b["low"], b["close"], b["volume"]] for b in w], dtype=np.float64)
        return {"state": "READY", "reason": None, "points": LOOKBACK, "windowStartTimestamp": int(ts[0]), "windowEndTimestamp": int(ts[-1]),
                "closeTimestamp": int(ts[-1] + tf_ms), "features": feats,
                "rd_ohlc_last": {k: w[-1][k] for k in ("rd_open", "rd_high", "rd_low", "rd_close")}}

    def missing_ranges(self, symbol: str) -> list[tuple[int, int]]:
        ts = list(self.minutes.get(symbol, []))
        return [(a + MINUTE_MS, b - MINUTE_MS) for a, b in zip(ts[:-1], ts[1:]) if b - a > MINUTE_MS]

    def bootstrap(self, symbol: str, history) -> int:
        """history: iterable of (ts, row) closed 1m bars, oldest first (e.g. from a HistoryProvider)."""
        n = 0
        for ts, row in history:
            self.ingest(symbol, ts, row)
            n += 1
        return n

    # ---------- persistence ----------
    def to_state(self) -> dict:
        return {"version": STATE_VERSION, "tfs": self.tfs, "last_ts": self.last_ts, "last_bar": self.last_bar, "partial": self.partial,
                "bars": {s: {tf: list(q) for tf, q in d.items()} for s, d in self.bars.items()},
                "minutes": {s: list(q) for s, q in self.minutes.items()}, "conflicts": self.conflicts}

    def save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_state()), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def load(self) -> None:
        st = json.loads(self.state_path.read_text(encoding="utf-8"))
        if st.get("version") != STATE_VERSION:
            raise ValueError("aggregator state version mismatch")
        self.last_ts = {k: int(v) for k, v in st["last_ts"].items()}
        self.last_bar = st["last_bar"]
        self.partial = st["partial"]
        self.bars = {s: {tf: deque(q, maxlen=KEEP_TF_BARS) for tf, q in d.items()} for s, d in st["bars"].items()}
        self.minutes = {s: deque(q, maxlen=LOOKBACK * 2) for s, q in st["minutes"].items()}
        self.conflicts = st.get("conflicts", 0)
