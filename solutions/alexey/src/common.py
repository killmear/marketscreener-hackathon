import json
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "manifests"
R = ROOT / "reports"
DATA = ROOT / "data"
A = ROOT / "artifacts"
COLS = ["rd_value", "open", "high", "low", "close", "volume"]
MIN = 60000
CLASSES = [-1, 0, 1]
NAMES = ["SELL_HOLD", "NEUTRAL", "BUY_HOLD"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                               default=lambda x: x.item()) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def valid(x):
    rd, o, h, l, c, v = x.T
    return (np.isfinite(x).all(axis=1) & (l > 0) & (l <= np.minimum(o, c))
            & (h >= np.maximum(o, c)) & (v >= 0))


CFG = read(ROOT / "configs/config.json")
