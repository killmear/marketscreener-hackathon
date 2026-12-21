"""One implementation for a batch of histories and a single online history."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from src.common import CFG, COLS, valid

N = CFG["lookback"]
NAMES = ["ret1", "ret5", "ret10", "ret30", "ret63", "abs_ret1", "body", "range",
         "position", "log_volume", "volume_change", "rd", "rd_delta1", "rd_delta10",
         "rd_mean", "rd_std", "rd_delta2", "rd_delta5", "rd_accel", "rd_vol",
         "rd_prev_move", "rd_short_gap", "ret2", "prev_ret", "ret3"]
NAMES += [f"{name}_{k}" for k in (5, 15, 63)
          for name in ("price_mean_gap", "volatility", "abs_move", "range_mean",
                       "price_location", "volume_ratio", "flat_fraction")]


def schema():
    return dict(version="features-v1", columns=COLS, shape=[N, 6], names=NAMES,
                dtype="float32", order="oldest_first", timeframe="1m",
                timestamp="open_unix_ms_utc", normalization="embedded in estimator")


def build(x):
    """x has shape [bars,6]. Returns features for every complete rolling window."""
    x = np.asarray(x, dtype="float64")
    if x.ndim != 2 or x.shape[1] != 6 or len(x) < N or not valid(x).all():
        raise ValueError("invalid history")
    rd, o, h, l, c, v = np.ascontiguousarray(x.T)
    end = slice(N-1, None)
    last = c[end]
    def lag(a, k):
        return a[N-1-k:-k]
    def roll(a, k):
        return sliding_window_view(a, k)[-len(last):]
    def pos(lo, hi):
        return np.divide(last-lo, hi-lo, out=np.full_like(last, .5), where=hi>lo)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        r = c[1:]/c[:-1]-1
        span = (h-l)/c
        lv = np.log1p(v)
        z = [last/lag(c, k)-1 for k in (1, 5, 10, 30, 63)]
        z += [abs(z[0]), last/o[end]-1, span[end], pos(l[end], h[end]), lv[end],
              lv[end]-lag(lv, 1), rd[end], rd[end]-lag(rd, 1), rd[end]-lag(rd, 10),
              roll(rd, N).mean(1), roll(rd, N).std(1),
              rd[end]-lag(rd, 2), rd[end]-lag(rd, 5), rd[end]-2*lag(rd,1)+lag(rd,2),
              roll(np.diff(rd), 15).std(1), lag(rd,1)-lag(rd,2),
              rd[end]-roll(rd, 5).mean(1), last/lag(c,2)-1, lag(c,1)/lag(c,2)-1,
              last/lag(c,3)-1]
        for k in (5, 15, 63):
            ret = roll(r, k)
            z.extend([last/roll(c, k).mean(1)-1, ret.std(1), abs(ret).mean(1),
                      roll(span, k).mean(1), pos(roll(l, k).min(1), roll(h, k).max(1)),
                      lv[end]-np.log1p(roll(v, k).mean(1)), (ret==0).mean(1)])
        features = np.column_stack(z).astype("float32")
        if not np.isfinite(features).all():
            raise ValueError("nonfinite features")
        return features
