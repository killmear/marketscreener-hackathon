"""Turn labels (TURN_DOWN=-1, NO_TURN=0, TURN_UP=1). Independent of signal_barrier.

Baseline definition (configurable):
  7-bar window: candidate t, left bars t-3..t-1, right bars t+1..t+3.
  top    : high[t] >= max(high[t-3..t+3])  and amplitude_top = min(high[t]-min(low[t-3..t-1]), high[t]-min(low[t+1..t+3]))
  bottom : low[t]  <= min(low[t-3..t+3])   and amplitude_bot = min(max(high[t-3..t-1])-low[t], max(high[t+1..t+3])-low[t])
  rolling significance threshold thr_t = k * mean(|c[i]-c[i-3]|) over the `scale_lookback` bars ending at t (past only), k = 0.65
  a candidate is an event if amplitude >= thr_t  (both sides must move -> a short one-sided pullback is not a turn)
  bars that are both a significant top and bottom (outside bar) are ambiguous -> excluded (internal UNCERTAIN)
  accept candidates in chronological order, at least four bars apart within one contiguous segment.
Timing: the event at t becomes known at close of t+3. Prediction at close of t+1.
"""
from __future__ import annotations

import numpy as np

from .direction import contiguous_span_ok


def _roll_past_mean(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    cs = np.concatenate([[0], np.cumsum(x)])
    out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def turn_labels(high: np.ndarray, low: np.ndarray, close: np.ndarray, seg: np.ndarray, p: dict) -> dict:
    Lb, Rb, sep, k, S = int(p["left"]), int(p["right"]), int(p["min_separation"]), float(p["significance_k"]), int(p["scale_lookback"])
    n = len(close)
    y = np.full(n, np.nan)
    score = np.zeros(n)
    move3 = np.full(n, np.nan)
    move3[3:] = np.abs(close[3:] - close[:-3])
    scale = _roll_past_mean(np.nan_to_num(move3), S)
    thr = k * scale
    back = max(S + 3, Lb)
    fwd = Rb
    ok = contiguous_span_ok(seg, back, fwd) & (thr > 0)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return {"y": y, "thr": thr, "excluded_ambiguous": 0}
    offs = np.arange(-Lb, Rb + 1)
    H = high[idx[:, None] + offs]
    Lw = low[idx[:, None] + offs]
    ht, lt = H[:, Lb], Lw[:, Lb]
    is_top = ht >= H.max(axis=1)
    is_bot = lt <= Lw.min(axis=1)
    amp_top = np.minimum(ht - Lw[:, :Lb].min(axis=1), ht - Lw[:, Lb + 1:].min(axis=1))
    amp_bot = np.minimum(H[:, :Lb].max(axis=1) - lt, H[:, Lb + 1:].max(axis=1) - lt)
    sig_top = is_top & (amp_top >= thr[idx])
    sig_bot = is_bot & (amp_bot >= thr[idx])
    amb = sig_top & sig_bot
    y[idx] = 0
    cand = np.zeros(n, dtype=np.int8)
    cand[idx[sig_top & ~amb]] = -1
    cand[idx[sig_bot & ~amb]] = 1
    score[idx[sig_top & ~amb]] = amp_top[sig_top & ~amb] / thr[idx[sig_top & ~amb]]
    score[idx[sig_bot & ~amb]] = amp_bot[sig_bot & ~amb] / thr[idx[sig_bot & ~amb]]
    # No later candidate can undo a previous event.
    prev = -sep
    for i in np.flatnonzero(cand):
        if i-prev >= sep or seg[i] != seg[prev]:
            y[i] = cand[i]
            prev = i
    y[idx[amb]] = np.nan
    return {"y": y, "thr": thr, "score": score, "excluded_ambiguous": int(amb.sum())}


def rule_baseline_turn(Xt: np.ndarray, k_scale: float = 0.65) -> np.ndarray:
    """Transparent rule on turn features (candidate = previous bar, confirmed by last bar):
    TURN_DOWN if prev bar high is the max of the last 4+1 bars and price already fell >= k*scale from it and
    it had risen >= k*scale into it; TURN_UP symmetric."""
    is_max, is_min, left_up, left_dn, drop, rise = (Xt[:, i] for i in range(6))
    pred = np.zeros(len(Xt), dtype=np.int8)
    down = (is_max > 0.5) & (left_up >= k_scale) & (drop >= k_scale)
    up = (is_min > 0.5) & (left_dn >= k_scale) & (rise >= k_scale)
    pred[down & ~up] = -1
    pred[up & ~down] = 1
    return pred


def label_definition(p: dict) -> dict:
    return {
        "name": "turn-detection", "version": p["version"], "classes": {"-1": "TURN_DOWN", "0": "NO_TURN", "1": "TURN_UP"},
        "inputs": ["high", "low", "close"], "excluded_inputs": ["signal_barrier"], "params": {k: v for k, v in p.items() if k != "version"},
        "rule": __doc__,
        "event_timestamp": "close of candidate bar t",
        "label_available_timestamp": "close of bar t+3",
        "model_prediction_time": "close of bar t+detect_delay_bars (default 1): the model sees the candidate and one confirming bar",
        "excluded": "ambiguous outside bars (both significant top and bottom) and bars whose span crosses a gap",
        "internal_states": "UNCERTAIN is not emitted; ambiguous samples are excluded from train/eval with reason 'ambiguous_outside_bar'",
        "not_a_trade": "a turn event is not a BUY/SELL command; NO_TURN never maps to BUY/SELL",
    }
