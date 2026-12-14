"""Part 5: decision layer (BUY=1 / SELL=-1 / NO_SIGNAL=0) on top of direction-state and turn-detection outputs.

Inputs per (symbol, 1m window end t):
  dir1m  : P(SELL_HOLD), P(NEUTRAL), P(BUY_HOLD) from direction-1m
  turn1m : P(TURN_DOWN), P(NO_TURN), P(TURN_UP) from turn-1m (candidate t-1, confirmed by t)
  dir_{5m,15m,1h}: probabilities of the LAST CLOSED higher-TF bar whose close_ts <= close of t, plus its age in minutes.
           A higher-TF input older than the latest closed bucket is treated as stale -> missing (NaN). Never an open bar.
Rule fusion (transparent baseline):
  BUY  if P_dir(BUY) >= tau_dir and P_turn(DOWN) < tau_turn and no fresh higher-TF SELL_HOLD with P >= tau_htf
  SELL symmetric; otherwise NO_SIGNAL
Learned fusion: HistGradientBoosting on the same inputs (NaN = missing natively), signal if max(P_buy, P_sell) >= tau.
Fitted on out-of-sample base-model predictions (base models trained on TRAIN only) of decision_fit period;
thresholds tuned on decision_tune period; evaluated on TEST.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from .constants import TF_MINUTES

HTF = ("5m", "15m", "1h")
DECISION_INPUTS = (["dir1m_sell", "dir1m_neutral", "dir1m_buy", "turn1m_down", "turn1m_none", "turn1m_up"]
                   + [f"dir{tf}_{c}" for tf in HTF for c in ("sell", "neutral", "buy")] + [f"dir{tf}_age_min" for tf in HTF])


def stale_limit_min(tf: str) -> int:
    return TF_MINUTES[tf] - 1


@dataclass
class RuleFusion:
    tau_dir: float = 0.5
    tau_turn: float = 0.5
    tau_htf: float = 0.6

    def predict(self, F: np.ndarray) -> np.ndarray:
        i = {n: k for k, n in enumerate(DECISION_INPUTS)}
        buy = (F[:, i["dir1m_buy"]] >= self.tau_dir) & (F[:, i["turn1m_down"]] < self.tau_turn)
        sell = (F[:, i["dir1m_sell"]] >= self.tau_dir) & (F[:, i["turn1m_up"]] < self.tau_turn)
        for tf in HTF:
            hs, hb = F[:, i[f"dir{tf}_sell"]], F[:, i[f"dir{tf}_buy"]]
            buy &= ~(np.nan_to_num(hs, nan=0) >= self.tau_htf)
            sell &= ~(np.nan_to_num(hb, nan=0) >= self.tau_htf)
        out = np.zeros(len(F), dtype=np.int64)
        out[buy & ~sell] = 1
        out[sell & ~buy] = -1
        return out

    def confidence(self, F: np.ndarray, pred: np.ndarray) -> np.ndarray:
        i = {n: k for k, n in enumerate(DECISION_INPUTS)}
        return np.where(pred == 1, F[:, i["dir1m_buy"]], np.where(pred == -1, F[:, i["dir1m_sell"]], F[:, i["dir1m_neutral"]]))


@dataclass
class LearnedFusion:
    model: object
    tau: float = 0.5
    version: str = ""
    meta: dict = field(default_factory=dict)
    active: list | None = None   # input columns used by the model (inputs never observed in the fit period are dropped)

    def proba(self, F):
        p = self.model.predict_proba(F if self.active is None else F[:, self.active])
        cls = list(self.model.classes_)
        return np.stack([p[:, cls.index(c)] if c in cls else np.zeros(len(F)) for c in (-1, 0, 1)], 1)

    def predict(self, F, P=None):
        P = self.proba(F) if P is None else P
        out = np.zeros(len(F), dtype=np.int64)
        buy = (P[:, 2] >= self.tau) & (P[:, 2] >= P[:, 0])
        sell = (P[:, 0] >= self.tau) & (P[:, 0] > P[:, 2])
        out[buy], out[sell] = 1, -1
        return out


def features_from_outputs(dir1m: np.ndarray, turn1m: np.ndarray | None, htf: dict) -> np.ndarray:
    """dir1m (N,3); turn1m (N,3) or None; htf: tf -> (probs (N,3) with NaN if missing, age_min (N,) NaN if missing)."""
    N = len(dir1m)
    t = turn1m if turn1m is not None else np.full((N, 3), np.nan)
    cols = [dir1m, t]
    ages = []
    for tf in HTF:
        P, age = htf.get(tf, (np.full((N, 3), np.nan), np.full(N, np.nan)))
        P = np.where((age > stale_limit_min(tf))[:, None] | np.isnan(age)[:, None], np.nan, P)
        cols.append(P)
        ages.append(np.where(age > stale_limit_min(tf), np.nan, age))
    return np.concatenate(cols + [np.stack(ages, 1)], axis=1)
