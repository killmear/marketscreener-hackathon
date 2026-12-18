"""Decision target (BUY=1, SELL=-1, NO_SIGNAL=0): an 'actionable' move, stricter than the direction state.

BUY  if z_H >= entry_z and the worst adverse excursion (min low over t+1..t+H vs close t) is above -max_adverse_z*sigma*sqrt(H)
SELL symmetric (max high excursion limited). Otherwise NO_SIGNAL. Built only from OHLC, never from signal_barrier.
Available at close of t+H. Used only for evaluating / fitting the decision layer, never as a feature.
"""
from __future__ import annotations

import numpy as np

from .direction import _rolling_std_past, contiguous_span_ok


def decision_labels(high, low, close, seg, p: dict) -> np.ndarray:
    H, L = int(p["H"]), int(p["vol_lookback"])
    lc = np.log(np.maximum(close, 1e-12))
    r = np.concatenate([[0], np.diff(lc)])
    sigma = np.maximum(_rolling_std_past(r, L), p["sigma_floor"])
    y = np.full(len(close), np.nan)
    idx = np.flatnonzero(contiguous_span_ok(seg, L, H))
    if len(idx) == 0:
        return y
    s = sigma[idx] * np.sqrt(H)
    z = (lc[idx + H] - lc[idx]) / s
    lo = np.min(np.stack([np.log(np.maximum(low[idx + k], 1e-12)) for k in range(1, H + 1)], 1), 1) - lc[idx]
    hi = np.max(np.stack([np.log(np.maximum(high[idx + k], 1e-12)) for k in range(1, H + 1)], 1), 1) - lc[idx]
    lab = np.zeros(len(idx))
    lab[(z >= p["entry_z"]) & (lo / s > -p["max_adverse_z"])] = 1
    lab[(z <= -p["entry_z"]) & (hi / s < p["max_adverse_z"])] = -1
    y[idx] = lab
    return y


def label_definition(p: dict) -> dict:
    return {"name": "decision", "version": p["version"], "classes": {"-1": "SELL", "0": "NO_SIGNAL", "1": "BUY"},
            "params": {k: v for k, v in p.items() if k != "version"}, "rule": __doc__,
            "label_available": "close of bar t+H", "excluded_inputs": ["signal_barrier"]}
