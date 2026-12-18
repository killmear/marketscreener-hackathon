"""MarketScreener DS and legacy inputs share the same validated internal window."""
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.common import COLS, MIN, valid
from src.service.rd_audit import observe

Timestamp = Annotated[int, Field(gt=0,lt=10**14)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Batch(Strict):
    timeframe: str
    lookbackSteps: int
    featureColumns: list[str]
    generatedAt: Timestamp
    items: list[dict] = Field(min_length=1,max_length=256)


class Window(Strict):
    symbol: str = Field(min_length=1,max_length=64, pattern=r"^\S+$")
    state: str
    reason: str | None
    pointCount: int
    windowStartTimestamp: Timestamp
    windowEndTimestamp: Timestamp
    timestamps: list[Timestamp]
    pointSymbols: list[str]
    closed: list[bool]
    features: list[list[float]]


class DSBatch(Batch):
    contractVersion: Literal["model-window-64x6-v1"]
    # readyOnly may filter out all instruments.
    items: list[dict] = Field(max_length=256)


Incoming = DSBatch | Batch


class Ready(Strict):
    symbol: str = Field(min_length=1, max_length=64, pattern=r"^\S+$")
    state: Literal["READY"]
    reason: None
    pointsCollected: int
    expectedPoints: int
    windowStartTimestamp: Timestamp
    windowEndTimestamp: Timestamp
    features: list[list[float]]


WARMUP = {"missing_joined_rows", "gap_detected", "stale_data", "not_enough_points"}


def check(w, generated, now, freshness):
    if w.state!="READY":
        return "WARMUP" if w.state=="WARMUP" else "NOT_READY"
    if (w.pointCount!=64 or any(len(z)!=64 for z in [w.timestamps,w.features,w.closed,w.pointSymbols])
        or any(len(row)!=6 for row in w.features)):
        return "SHAPE"
    if any(s!=w.symbol for s in w.pointSymbols):
        return "MIXED_SYMBOL"
    ts = w.timestamps
    if ts[0]!=w.windowStartTimestamp or ts[-1]!=w.windowEndTimestamp or ts[0]%MIN:
        return "TIMESTAMP"
    if any(b-a!=MIN for a,b in zip(ts,ts[1:])):
        return "GAP_OR_DUPLICATE"
    if not all(w.closed) or ts[-1]+MIN>generated or generated>now:
        return "UNCLOSED_OR_FUTURE"
    if now-(ts[-1]+MIN)>freshness:
        return "STALE"


def reject(reason, pid):
    return dict(status="SKIPPED",reason=reason,processingId=pid)



def normalize(batch, item, pid, now, freshness, alias=False):
    """Keep row-level failures local to the instrument, including mixed batches."""
    ds = isinstance(batch, DSBatch)
    # check() measures from close. DS age is measured from the final row timestamp.
    limit = 14 * MIN if ds else freshness

    def stop(code):
        return None, reject(code, pid), limit

    if batch.timeframe != "1m" or batch.lookbackSteps != 64 or batch.featureColumns != COLS:
        return stop("SCHEMA")
    if item.get("state") == "WARMUP":
        reason = item.get("reason")
        if not ds:
            return stop("WARMUP")
        if not isinstance(reason, str) or reason not in WARMUP:
            return stop("INVALID_DATA")
        return None, dict(reject("WARMUP", pid), sourceReason=reason), limit
    try:
        if ds:
            row = Ready.model_validate(item)
            if row.pointsCollected != 64 or row.expectedPoints != 64:
                return stop("SHAPE")
            if row.windowEndTimestamp - row.windowStartTimestamp != 63 * MIN:
                return stop("GAP_OR_DUPLICATE")
            # READY guarantees continuity upstream. Boundaries alone cannot prove it.
            w = Window(
                **row.model_dump(exclude={"pointsCollected", "expectedPoints"}),
                pointCount=64, pointSymbols=[row.symbol] * 64, closed=[True] * 64,
                timestamps=[row.windowStartTimestamp + i * MIN for i in range(64)]
            )
        else:
            if alias and "points" in item and "pointCount" not in item:
                item = item.copy()
                item["pointCount"] = item.pop("points")
            w = Window.model_validate(item)
        problem = check(w, batch.generatedAt, now, limit)
        if problem:
            return stop(problem)
        if not valid(np.asarray(w.features, dtype="float64")).all():
            return stop("INVALID_DATA")
        return w, None, limit
    except (ValidationError, TypeError, ValueError, OverflowError):
        return stop("INVALID_DATA")


def monitor_window(batch, w, path, now):
    if isinstance(batch, DSBatch):
        return observe(path, w, now)
