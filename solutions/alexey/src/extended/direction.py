"""Direction-state labels (SELL_HOLD=-1, NEUTRAL=0, BUY_HOLD=1), built only from close prices.

For bar t (its close is the prediction moment):
  sigma_t = std of 1-bar log returns over the `vol_lookback` bars ending at t (past only), floored
  z      = (log c[t+H] - log c[t]) / (sigma_t * sqrt(H))
  up     = share of closes c[t+1..t+H] strictly above c[t]; down analogously
  BUY_HOLD  if z >  deadband and up   >= consistency  (sustained rise, not a one-bar spike)
  SELL_HOLD if z < -deadband and down >= consistency
  NEUTRAL   otherwise
The label for t uses future bars and becomes known at close of t+H (label_available_ts).
Bars whose [t-vol_lookback, t+H] span is not inside one contiguous segment get NaN (excluded).
signal_barrier is not an input.
"""
from __future__ import annotations

import numpy as np

from .constants import MINUTE_MS


def _rolling_std_past(r: np.ndarray, n: int) -> np.ndarray:
    """std of r[i-n+1..i] (inclusive), NaN for i < n-1."""
    out = np.full(len(r), np.nan)
    if len(r) < n:
        return out
    cs = np.concatenate([[0], np.cumsum(r)])
    cs2 = np.concatenate([[0], np.cumsum(r * r)])
    s = cs[n:] - cs[:-n]
    s2 = cs2[n:] - cs2[:-n]
    var = np.maximum(s2 / n - (s / n) ** 2, 0)
    out[n - 1:] = np.sqrt(var)
    return out


def contiguous_span_ok(seg: np.ndarray, back: int, fwd: int) -> np.ndarray:
    n = len(seg)
    ok = np.zeros(n, dtype=bool)
    if n == 0:
        return ok
    idx = np.arange(n)
    lo, hi = idx - back, idx + fwd
    valid = (lo >= 0) & (hi < n)
    ok[valid] = seg[lo[valid]] == seg[hi[valid]]
    return ok


def direction_labels(close: np.ndarray, seg: np.ndarray, p: dict) -> dict:
    H, L = int(p["H"]), int(p["vol_lookback"])
    lc = np.log(np.maximum(close, 1e-12))
    r = np.concatenate([[np.nan], np.diff(lc)])
    sigma = _rolling_std_past(np.nan_to_num(r), L)  # r[t-L+1..t]
    sigma = np.maximum(sigma, p["sigma_floor"])
    n = len(close)
    y = np.full(n, np.nan)
    ok = contiguous_span_ok(seg, L, H)
    idx = np.flatnonzero(ok)
    if len(idx):
        fut = np.stack([lc[idx + k] for k in range(1, H + 1)], axis=1)
        z = (lc[idx + H] - lc[idx]) / (sigma[idx] * np.sqrt(H))
        up = (fut > lc[idx, None]).mean(axis=1)
        dn = (fut < lc[idx, None]).mean(axis=1)
        lab = np.zeros(len(idx))
        lab[(z > p["deadband_z"]) & (up >= p["consistency"])] = 1
        lab[(z < -p["deadband_z"]) & (dn >= p["consistency"])] = -1
        y[idx] = lab
    return {"y": y, "sigma": sigma, "avail_offset_bars": H}


def label_available_ts(ts: np.ndarray, H: int, tf_minutes: int = 1) -> np.ndarray:
    """Bar timestamps are bar OPEN times; label for t is known at close of bar t+H."""
    return ts + (H + 1) * tf_minutes * MINUTE_MS


def rule_baseline_direction(X_rule_z: np.ndarray, up_frac_10: np.ndarray, p: dict) -> np.ndarray:
    """Transparent rule: the same definition applied to the PAST H bars (momentum persists).
    X_rule_z = (log c[t]-log c[t-10])/(sigma*sqrt(10)), up_frac_10 = share(up)-share(down) of last 10 returns."""
    pred = np.zeros(len(X_rule_z), dtype=np.int8)
    thr_frac = 2 * p["consistency"] - 1  # (up-down) share equivalent of `consistency`
    pred[(X_rule_z > p["deadband_z"]) & (up_frac_10 >= thr_frac)] = 1
    pred[(X_rule_z < -p["deadband_z"]) & (up_frac_10 <= -thr_frac)] = -1
    return pred


def label_definition(p: dict) -> dict:
    return {
        "name": "direction-state", "version": p["version"], "classes": {"-1": "SELL_HOLD", "0": "NEUTRAL", "1": "BUY_HOLD"},
        "inputs": ["close"], "excluded_inputs": ["signal_barrier"],
        "params": {k: v for k, v in p.items() if k != "version"},
        "rule": "z=(log c[t+H]-log c[t])/(sigma_t*sqrt(H)), sigma_t=max(std(1-bar log-returns over vol_lookback bars ending at t), sigma_floor); "
                "BUY_HOLD if z>deadband_z and share(c[t+1..t+H]>c[t])>=consistency; SELL_HOLD symmetric; else NEUTRAL",
        "event_time": "close of bar t (timestamp = bar open, close = ts + 1 bar)",
        "label_available": "close of bar t+H (ts + (H+1) bars)",
        "excluded": "bars whose span [t-vol_lookback, t+H] crosses a gap / segment boundary or data edge (NaN label)",
        "ambiguous": "moves that are large but not consistent (spike then revert) or consistent but small -> NEUTRAL",
    }
