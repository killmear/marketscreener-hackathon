"""Causal feature builder.

Every feature is a function of ONE input window W[64][6] (rows old -> new, columns
rd_value, open, high, low, close, volume). The very same function is used offline
(batched over sliding windows) and online (one window from the API), so there is no
offline/online skew by construction; tests/test_features.py checks it explicitly.
The last row of the window is the last CLOSED bar; nothing after it is used.
"""
from __future__ import annotations

import numpy as np

from .constants import LOOKBACK

FEATURE_VERSION = "feat-v1"
EPS = 1e-12

_RET_K = (1, 3, 5, 10, 20, 40, 63)


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    a = 2.0 / (span + 1.0)
    out = np.empty_like(x)
    out[:, 0] = x[:, 0]
    for i in range(1, x.shape[1]):
        out[:, i] = a * x[:, i] + (1 - a) * out[:, i - 1]
    return out


def _slope(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = y.shape[1]
    t = np.arange(n, dtype=np.float64)
    t = t - t.mean()
    yc = y - y.mean(axis=1, keepdims=True)
    b = (yc * t).sum(axis=1) / (t * t).sum()
    resid = yc - b[:, None] * t
    ss_tot = (yc * yc).sum(axis=1)
    r2 = 1 - (resid * resid).sum(axis=1) / np.maximum(ss_tot, EPS)
    r2 = np.where(ss_tot < EPS, 0.0, r2)
    return b, r2


def feature_names() -> list[str]:
    names = [f"ret_{k}" for k in _RET_K]
    names += ["vol_10", "vol_30", "vol_63", "vol_ratio_10_63"]
    names += ["zret_5", "zret_10", "zret_20", "zret_63"]
    names += ["hl_10", "hl_63", "pos_in_range", "dist_max", "dist_min", "up_frac_10", "up_frac_30"]
    names += ["macd", "ema12_slope", "rsi14", "trend_slope_z", "trend_r2", "eff_ratio_20", "eff_ratio_63"]
    names += ["body_last", "body_mean5", "upper_wick5", "lower_wick5", "flat_frac_63"]
    names += ["rd_last", "rd_d1", "rd_d5", "rd_d20", "rd_z", "rd_slope", "rd_r2", "rd_range"]
    names += ["lv_last_rel", "lv_10_rel", "v_z", "zero_vol_frac", "signed_vol_10"]
    names += ["rule_dir_z"]
    return names


def build_features(W: np.ndarray) -> np.ndarray:
    """W: (N, 64, 6) float64 -> (N, F) float32. Pure function of the window."""
    W = np.asarray(W, dtype=np.float64)
    if W.ndim == 2:
        W = W[None]
    assert W.shape[1] == LOOKBACK and W.shape[2] == 6, W.shape
    rd, o, h, l, c, v = (W[:, :, i] for i in range(6))
    lc = np.log(np.maximum(c, EPS))
    r1 = np.diff(lc, axis=1)  # 63
    F = []
    for k in _RET_K:
        F.append(lc[:, -1] - lc[:, -1 - k])
    v10, v30, v63 = r1[:, -10:].std(axis=1), r1[:, -30:].std(axis=1), r1.std(axis=1)
    F += [v10, v30, v63, v10 / (v63 + 1e-6)]
    sig = np.maximum(v63, 1e-4)
    for k in (5, 10, 20, 63):
        F.append((lc[:, -1] - lc[:, -1 - k]) / (sig * np.sqrt(k)))
    lhl = np.log(np.maximum(h, EPS) / np.maximum(l, EPS))
    F += [lhl[:, -10:].mean(axis=1), lhl.mean(axis=1)]
    hmax, lmin = h.max(axis=1), l.min(axis=1)
    F.append((c[:, -1] - lmin) / np.maximum(hmax - lmin, EPS) * (hmax > lmin))
    F += [np.log(np.maximum(c[:, -1], EPS) / np.maximum(hmax, EPS)), np.log(np.maximum(c[:, -1], EPS) / np.maximum(lmin, EPS))]
    F += [(r1[:, -10:] > 0).mean(axis=1) - (r1[:, -10:] < 0).mean(axis=1), (r1[:, -30:] > 0).mean(axis=1) - (r1[:, -30:] < 0).mean(axis=1)]
    e12, e26 = _ema(lc, 12), _ema(lc, 26)
    F += [(e12[:, -1] - e26[:, -1]) / sig, (e12[:, -1] - e12[:, -4]) / sig]
    up = np.where(r1[:, -14:] > 0, r1[:, -14:], 0).mean(axis=1)
    dn = np.where(r1[:, -14:] < 0, -r1[:, -14:], 0).mean(axis=1)
    F.append(np.where(up + dn > 0, up / np.maximum(up + dn, EPS), 0.5))
    b, r2 = _slope(lc)
    F += [b * LOOKBACK / (sig * np.sqrt(LOOKBACK)), r2]
    for k in (20, 63):
        path = np.abs(r1[:, -k:]).sum(axis=1)
        F.append(np.where(path > 0, np.abs(lc[:, -1] - lc[:, -1 - k]) / np.maximum(path, EPS), 0.0))
    rng = np.maximum(h - l, EPS)
    body = (c - o) / rng * (h > l)
    F += [body[:, -1], body[:, -5:].mean(axis=1)]
    F.append(((h - np.maximum(o, c)) / rng * (h > l))[:, -5:].mean(axis=1))
    F.append(((np.minimum(o, c) - l) / rng * (h > l))[:, -5:].mean(axis=1))
    F.append((h[:, 1:] == l[:, 1:]).mean(axis=1))
    rdm, rds = rd.mean(axis=1), rd.std(axis=1)
    rb, rr2 = _slope(rd)
    F += [rd[:, -1], rd[:, -1] - rd[:, -2], rd[:, -1] - rd[:, -6], rd[:, -1] - rd[:, -21],
          np.where(rds > 1e-9, (rd[:, -1] - rdm) / np.maximum(rds, 1e-9), 0.0), rb, rr2, rd.max(axis=1) - rd.min(axis=1)]
    lv = np.log1p(np.maximum(v, 0))
    lvm, lvs = lv.mean(axis=1), lv.std(axis=1)
    F += [lv[:, -1] - lvm, lv[:, -10:].mean(axis=1) - lvm, np.where(lvs > 1e-9, (lv[:, -1] - lvm) / np.maximum(lvs, 1e-9), 0.0), (v == 0).mean(axis=1)]
    sv = (np.sign(r1[:, -10:]) * lv[:, -10:]).sum(axis=1) / np.maximum(lv[:, -10:].sum(axis=1), EPS)
    F.append(sv)
    # transparent rule-baseline score (past momentum, same scale as the label): also an input feature
    F.append((lc[:, -1] - lc[:, -11]) / (sig * np.sqrt(10)))
    X = np.stack(F, axis=1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X.astype(np.float32)


def turn_feature_names() -> list[str]:
    return ["t_is_max4", "t_is_min4", "t_left_up_z", "t_left_dn_z", "t_drop_z", "t_rise_z", "t_bar_ret_z", "t_prev_bar_ret_z", "t_hl_rel"]


def build_turn_features(W: np.ndarray) -> np.ndarray:
    """Extra features for turn detection: candidate bar = W[-2] (detect_delay_bars=1), confirmed by the last bar W[-1].
    Uses only the window; scale = mean |3-bar close change| over the window (same idea as the label threshold)."""
    W = np.asarray(W, dtype=np.float64)
    if W.ndim == 2:
        W = W[None]
    h, l, c = W[:, :, 2], W[:, :, 3], W[:, :, 4]
    scale = np.maximum(np.abs(c[:, 3:] - c[:, :-3]).mean(axis=1), EPS)
    ht, lt = h[:, -2], l[:, -2]
    F = [
        (ht >= h[:, -5:-2].max(axis=1)) & (ht >= h[:, -1]),
        (lt <= l[:, -5:-2].min(axis=1)) & (lt <= l[:, -1]),
        (ht - l[:, -5:-2].min(axis=1)) / scale,
        (h[:, -5:-2].max(axis=1) - lt) / scale,
        (ht - l[:, -1]) / scale,
        (h[:, -1] - lt) / scale,
        (c[:, -1] - c[:, -2]) / scale,
        (c[:, -2] - c[:, -3]) / scale,
        (ht - lt) / scale,
    ]
    X = np.stack([np.asarray(f, dtype=np.float64) for f in F], axis=1)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def feature_schema() -> dict:
    return {
        "feature_version": FEATURE_VERSION,
        "input": {"lookbackSteps": LOOKBACK, "featureColumns": ["rd_value", "open", "high", "low", "close", "volume"],
                  "order": "rows old -> new; last row = last closed bar", "dtype": "float64, finite"},
        "direction_features": feature_names(),
        "turn_extra_features": turn_feature_names(),
        "normalization": "none fitted: all features are scale-free transforms computed inside the window (log-returns, ratios, z-scores within window); tree model needs no scaler",
        "causality": "each feature uses only rows of the window ending at the prediction bar",
    }
