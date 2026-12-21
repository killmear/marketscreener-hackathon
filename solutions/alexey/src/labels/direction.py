import numpy as np
from src.common import CFG


def label(close):
    """Rows are the reference close plus H consecutive future closes."""
    if close.ndim != 2 or close.shape[1] != CFG["horizon"] + 1:
        raise ValueError("incomplete horizon")
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("invalid close")
    # Multiplication avoids an apparent threshold crossing from 100.2/100 - 1.
    d, k = CFG["deadband"], CFG["min_hits"]
    up = close[:, 1:] > close[:, :1] * (1 + d)
    down = close[:, 1:] < close[:, :1] * (1 - d)
    return ((up[:, -1] & (up.sum(1) >= k)).astype("int8")
            - (down[:, -1] & (down.sum(1) >= k)).astype("int8"))
