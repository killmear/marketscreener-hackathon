"""Slice by UTC BEFORE computing examples. Each group is one instrument."""
import sys
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from src.common import CFG, DATA, M, MIN, ROOT, CLASSES, NAMES, digest, valid, read, write
from src.features.builder import build, schema, N
from src.labels.direction import label

H = CFG["horizon"]
SPLITS = ("train", "validation", "test")
BOUNDS = [pd.Timestamp(d, tz="UTC").value//1000000 for d in CFG["bounds_utc"]]


def inside(x, split):
    i = SPLITS.index(split)
    return x[(x[:, 0]>=BOUNDS[i]) & (x[:, 0]<BOUNDS[i+1])]


def examples(x):
    if not len(x):
        return
    t = x[:, 0]
    dup = np.diff(t) == 0
    ok = valid(x[:, 1:]) & ~(np.r_[dup, False] | np.r_[False, dup])
    ok &= np.isfinite(t) & (t % MIN == 0)
    cuts = np.flatnonzero((np.diff(t)!=MIN) | ~ok[1:] | ~ok[:-1]) + 1
    for s in np.split(x, cuts):
        if len(s) < N+H:
            continue
        times = s[N-1:-H, 0].astype("int64")
        y = label(sliding_window_view(s[N-1:, 5], H+1))
        yield times, build(s[:-H, 1:]), y


def prepare(split):
    meta = read(M/"dataset-manifest.json")
    keys = list(meta["symbols"])
    fdir = DATA/"features"/split
    fdir.mkdir(exist_ok=True, parents=True)
    total = 0
    chunks = []
    for sid, symbol in enumerate(keys):
        p = DATA/"processed"/(symbol+".npy")
        if digest(p) != meta["symbols"][symbol]["processed_sha256"]:
            raise ValueError("Run audit again")
        x = inside(np.load(p), split)
        total += len(x)
        for t, f, y in examples(x):
            chunks.append((np.full(len(t), sid, dtype="int16"), t, f, y))
    arrays = [np.concatenate(a) for a in zip(*chunks)]
    del chunks
    hashes = {}
    for key, a in zip(["symbol", "timestamp", "X", "y"], arrays):
        p = fdir/(key+".npy")
        np.save(p, a)
        hashes[key] = digest(p)
    y = arrays[-1]
    result = dict(rows=total, eligible=len(y), excluded=total-len(y), coverage=len(y)/total,
                  distribution=dict(zip(NAMES, np.bincount(y+1, minlength=3))),
                  samples_sha256=hashes, dataset_sha256=digest(M/"dataset-manifest.json"),
                  config_sha256=digest(ROOT/"configs/config.json"),
                  sources={k:digest(ROOT/k) for k in ["src/data/prepare.py","src/labels/direction.py",
                                                       "src/features/builder.py","src/common.py"]})
    write(M/(split+".json"), result)
    print(split, result, flush=True)


def load(split):
    meta = read(M/(split+".json"))
    if (meta["dataset_sha256"] != digest(M/"dataset-manifest.json")
        or meta["config_sha256"] != digest(ROOT/"configs/config.json")
        or any(digest(ROOT/k)!=v for k,v in meta["sources"].items())):
        raise ValueError("Rebuild examples")
    result = []
    for k in ("symbol","timestamp","X","y"):
        p = DATA/"features"/split/(k+".npy")
        if digest(p)!=meta["samples_sha256"][k]:
            raise ValueError("Feature checksum mismatch")
        result.append(np.load(p, mmap_mode="r"))
    return result


if __name__ == "__main__":
    write(M/"feature-schema.json", schema())
    write(M/"label-definition.json", dict(version="labels-v1", classes=dict(zip(CLASSES,NAMES)),
          horizon=H, deadband=CFG["deadband"], min_hits=CFG["min_hits"],
          condition="strict crossings vs close[t], including t+H; otherwise 0",
          available="timestamp[t]+(H+1)*60000 ms, open timestamps",
          eligibility="64+10 valid consecutive minutes of one symbol and split; no imputation",
          utc_half_open=CFG["bounds_utc"]))
    for s in (sys.argv[1:] or SPLITS[:2]):
        prepare(s)
