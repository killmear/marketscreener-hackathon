"""Evaluation metrics: per-class report, confusion matrix, macro F1, state/turn/decision sequence metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

LABELS = [-1, 0, 1]


def class_report(y, p, names: dict) -> dict:
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y, p, labels=LABELS)
    return {
        "n": int(len(y)),
        "per_class": {names[c]: {"precision": round(float(pr[i]), 4), "recall": round(float(rc[i]), 4), "f1": round(float(f1[i]), 4), "support": int(sup[i])} for i, c in enumerate(LABELS)},
        "macro_f1": round(float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0)), 4),
        "accuracy": round(float((y == p).mean()), 4) if len(y) else None,
        "confusion_matrix": {"labels": [names[c] for c in LABELS], "rows_true_cols_pred": cm.tolist()},
        "pred_distribution": {names[c]: int((p == c).sum()) for c in LABELS},
    }


def sequence_breaks(sym, ts, tf_ms) -> np.ndarray:
    """True where a new contiguous sequence starts."""
    b = np.ones(len(ts), dtype=bool)
    b[1:] = (sym[1:] != sym[:-1]) | (ts[1:] - ts[:-1] != tf_ms)
    return b


def _runs(x, brk):
    """Run boundaries of equal values inside contiguous sequences."""
    start = brk.copy()
    start[1:] |= x[1:] != x[:-1]
    idx = np.flatnonzero(start)
    lens = np.diff(np.concatenate([idx, [len(x)]]))
    return idx, lens


def state_metrics(y, p, brk, names) -> dict:
    out = {}
    pi, pl = _runs(p, brk)
    ti, tl = _runs(y, brk)
    for c in LABELS:
        out[f"mean_run_len_pred_{names[c]}"] = round(float(pl[p[pi] == c].mean()), 2) if (p[pi] == c).any() else None
        out[f"mean_run_len_true_{names[c]}"] = round(float(tl[y[ti] == c].mean()), 2) if (y[ti] == c).any() else None
    sw = np.zeros(len(p), dtype=bool)
    sw[1:] = (~brk[1:]) & (p[1:] != p[:-1])
    swt = np.zeros(len(y), dtype=bool)
    swt[1:] = (~brk[1:]) & (y[1:] != y[:-1])
    n = len(p)
    out["switches_per_1000_bars_pred"] = round(1000 * sw.sum() / max(n, 1), 2)
    out["switches_per_1000_bars_true"] = round(1000 * swt.sum() / max(n, 1), 2)
    into_dir = sw & (p != 0)
    out["false_switch_rate"] = round(float((into_dir & (y != p)).sum() / max(into_dir.sum(), 1)), 4)
    out["one_bar_flicker_share"] = round(float((pl == 1).mean()), 4) if len(pl) else None
    # delay: for each true BUY/SELL run of >=3 bars, bars until the prediction first matches inside the run
    delays, missed = [], 0
    for s, L in zip(ti, tl):
        c = y[s]
        if c == 0 or L < 3:
            continue
        hit = np.flatnonzero(p[s:s + L] == c)
        if len(hit):
            delays.append(int(hit[0]))
        else:
            missed += 1
    tot = len(delays) + missed
    out["true_runs_ge3"] = tot
    out["delay_bars_median"] = float(np.median(delays)) if delays else None
    out["delay_bars_mean"] = round(float(np.mean(delays)), 2) if delays else None
    out["missed_run_share"] = round(missed / tot, 4) if tot else None
    return out


def turn_event_metrics(y, p, brk, tol: int = 1) -> dict:
    """Event-level precision/recall with +-tol bar tolerance inside contiguous sequences."""
    out = {}
    seq_id = np.cumsum(brk)
    n = len(y)
    for c, name in ((-1, "TURN_DOWN"), (1, "TURN_UP")):
        pe, te = np.flatnonzero(p == c), np.flatnonzero(y == c)
        def matched(src, dst):
            if len(dst) == 0 or len(src) == 0:
                return np.zeros(len(src), dtype=bool)
            m = np.zeros(len(src), dtype=bool)
            for o in range(-tol, tol + 1):
                j = src + o
                ok = (j >= 0) & (j < n)
                jj = j[ok]
                hit = np.zeros(len(src), dtype=bool)
                hit[ok] = (y[jj] == c if dst is te else p[jj] == c) & (seq_id[jj] == seq_id[src[ok]])
                m |= hit
            return m
        tp_p = matched(pe, te).sum()
        tp_t = matched(te, pe).sum() if len(te) else 0
        prec = tp_p / len(pe) if len(pe) else 0.0
        rec = tp_t / len(te) if len(te) else 0.0
        out[name] = {"pred_events": int(len(pe)), "true_events": int(len(te)), "precision_tol": round(float(prec), 4),
                     "recall_tol": round(float(rec), 4), "f1_tol": round(float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0, 4),
                     "false_turn_rate": round(1 - float(prec), 4) if len(pe) else None, "miss_rate": round(1 - float(rec), 4) if len(te) else None}
    out["pred_events_per_1000_bars"] = round(1000 * float((p != 0).sum()) / max(n, 1), 2)
    out["true_events_per_1000_bars"] = round(1000 * float((y != 0).sum()) / max(n, 1), 2)
    out["tolerance_bars"] = tol
    return out


def decision_metrics(y, p, brk) -> dict:
    sig = p != 0
    out = {
        "signals": int(sig.sum()), "no_signal_share": round(float(1 - sig.mean()), 4) if len(p) else None,
        "signal_precision": round(float((p[sig] == y[sig]).mean()), 4) if sig.any() else None,
        "opposite_decisions": int(((p == 1) & (y == -1)).sum() + ((p == -1) & (y == 1)).sum()),
        "false_decisions": int((sig & (p != y)).sum()),
        "false_decision_rate": round(float((sig & (p != y)).sum() / max(sig.sum(), 1)), 4),
        "signals_per_1000_bars": round(1000 * float(sig.sum()) / max(len(p), 1), 2),
    }
    # delay: for each true BUY/SELL run, bars until first matching signal
    ti, tl = _runs(y, brk)
    d = [int(np.flatnonzero(p[s:s + L] == y[s])[0]) for s, L in zip(ti, tl) if y[s] != 0 and (p[s:s + L] == y[s]).any()]
    nruns = int(sum(1 for s in ti if y[s] != 0))
    out["delay_bars_median"] = float(np.median(d)) if d else None
    out["covered_true_runs_share"] = round(len(d) / nruns, 4) if nruns else None
    return out


def per_period(y, p, ts, day_ms=86_400_000) -> dict:
    days = ts // day_ms
    import datetime as dt
    res = {}
    for d in np.unique(days):
        m = days == d
        key = dt.datetime.fromtimestamp(int(d) * 86400, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        res[key] = {"n": int(m.sum()), "macro_f1": round(float(f1_score(y[m], p[m], labels=LABELS, average="macro", zero_division=0)), 4),
                    "accuracy": round(float((y[m] == p[m]).mean()), 4)}
    return res
