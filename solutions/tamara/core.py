import numpy as np

COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
CLASSES = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}
MINUTE = 60_000
LOOKBACK = 64
SCHEMA = "direction-1m-v1"
FEATURES = ["return_5", "return_15", "return_63", "volatility_63",
            "mean_relative_range", "rd_delta", "relative_volume"]


def valid_bars(bars):
    return (
        bars.ndim == 2 and bars.shape[1] == len(COLUMNS)
        and np.isfinite(bars).all() and (bars[:, 1:5] > 0).all()
        and (bars[:, 5] >= 0).all()
        and (bars[:, 2] >= np.maximum(bars[:, 1], bars[:, 4])).all()
        and (bars[:, 3] <= np.minimum(bars[:, 1], bars[:, 4])).all()
    )


def features(window):
    rd, _, high, low, close, volume = np.moveaxis(window, -1, 0)
    returns = np.diff(np.log(close), axis=-1)
    return np.stack([
        returns[..., -5:].sum(axis=-1), returns[..., -15:].sum(axis=-1),
        returns.sum(axis=-1), returns.std(axis=-1),
        ((high - low) / close).mean(axis=-1), rd[..., -1] - rd[..., 0],
        volume[..., -1] / np.maximum(volume.mean(axis=-1), 1e-12),
    ], axis=-1)


def label(close, deadband, persistence):
    path = close[..., 1:] / close[..., :1] - 1
    direction = np.sign(path[..., -1])
    accepted = (np.abs(path[..., -1]) >= deadband) & (
        np.mean(direction[..., None] * path > 0, axis=-1) >= persistence
    )
    return np.where(accepted, direction, 0).astype(np.int8)
