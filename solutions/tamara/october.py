"""Reproducible partner-archive run, bounded window batches per instrument."""
import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import sklearn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import CLASSES, COLUMNS, FEATURES, LOOKBACK, MINUTE, SCHEMA, features, label
from infer import Inference, Receiver
from train import dump

INDICES = [i for i, name in enumerate(FEATURES) if name != "rd_delta"]


def read_symbol(archive, paths, checksums, symbol, manifest, audit):
    frames = []
    for path in paths:
        raw = archive.read(path)
        digest = hashlib.sha256(raw).hexdigest()
        if checksums.get(path) != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")
        frame = pd.read_csv(io.BytesIO(raw), usecols=["timestamp", "symbol", *COLUMNS],
                            dtype={"symbol": str}, keep_default_na=False)
        if not (frame.pop("symbol") == symbol).all():
            raise ValueError(f"symbol mismatch: {path}")
        frame = frame.apply(pd.to_numeric, errors="coerce")
        ts = frame["timestamp"]
        manifest.append(dict(path=path, sha256=digest, bytes=len(raw), rows=len(frame),
                             start_ms=int(ts.min()), end_ms=int(ts.max())))
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    time = frame["timestamp"]
    bars = frame[COLUMNS].to_numpy(dtype=float)
    key = (time > 0) & (time % MINUTE == 0)
    duplicate = time.duplicated(keep=False) & key
    _, op, hi, lo, close, volume = bars.T
    valid = (np.isfinite(bars).all(axis=1) & (lo > 0) & (op > 0) & (close > 0)
             & (hi >= np.maximum(op, close)) & (lo <= np.minimum(op, close)) & (volume >= 0))
    keep = key & ~duplicate & valid
    audit.update(dict(rows=len(frame), invalid_timestamp=int((~key).sum()),
                      duplicate_rows=int(duplicate.sum()), invalid_ohlcv_or_rd=int((~valid).sum()),
                      retained=int(keep.sum()), out_of_order=int((time.diff() < 0).sum())))
    timestamps = time[keep].to_numpy(dtype=np.int64)
    order = np.argsort(timestamps)
    return timestamps[order], bars[keep.to_numpy()][order]


def make_samples(times, bars, edges, cfg, audit):
    h = cfg["horizon"]
    if len(times) < LOOKBACK + h:
        return
    breaks = np.diff(times) != MINUTE
    audit["gaps_between_valid_bars"] += int(breaks.sum())
    cumulative = np.r_[0, breaks.cumsum()]
    ends = np.arange(LOOKBACK - 1, len(times) - h)
    starts = ends - LOOKBACK + 1
    contiguous = cumulative[starts] == cumulative[ends + h]
    audit["windows_crossing_gap"] += int((~contiguous).sum())
    split = np.searchsorted(edges, times[ends], side="right")
    for j in range(3):
        keep = contiguous & (split == j)
        if j:
            keep &= times[starts] >= edges[j - 1]
        if j < 2:
            keep &= times[ends + h] < edges[j]
        audit["windows_crossing_split"] += int((contiguous & (split == j)).sum() - keep.sum())
        windows = sliding_window_view(bars, LOOKBACK, axis=0).swapaxes(1, 2)[starts[keep]]
        future = sliding_window_view(bars[:, 4], h + 1)[ends[keep]]
        x = features(windows)[:, INDICES]
        y = label(future, cfg["deadband"], cfg["persistence"])
        yield j, times[ends[keep]], x, y


def dynamics(times, symbols, truth, prediction, tolerance=10):
    adjacent = (np.diff(times) == MINUTE) & (symbols[1:] == symbols[:-1])
    pred_change = adjacent & (prediction[1:] != prediction[:-1])
    true_change = adjacent & (truth[1:] != truth[:-1])
    starts = np.r_[0, np.flatnonzero(~adjacent | pred_change) + 1]
    lengths = np.diff(np.r_[starts, len(times)])
    cut = np.r_[0, np.cumsum(~adjacent)]
    def transitions(mask):
        result = defaultdict(list)
        for i in np.flatnonzero(mask) + 1:
            result[(int(cut[i]), int((truth if mask is true_change else prediction)[i]))].append(int(times[i]))
        return result
    expected = transitions(true_change)
    observed = transitions(pred_change)
    delays = []
    for key, predicted_times in observed.items():
        candidates = expected.get(key, [])
        i = 0
        for ts in predicted_times:
            while i < len(candidates) and candidates[i] < ts - tolerance * MINUTE:
                i += 1
            if i < len(candidates) and candidates[i] <= ts:
                delays.append((ts - candidates[i]) // MINUTE)
                i += 1
    unmatched = int(pred_change.sum()) - len(delays)
    return dict(predicted_median_run_min={name: float(np.median(lengths[prediction[starts] == cls]))
                 if np.any(prediction[starts] == cls) else None for cls, name in CLASSES.items()},
                true_transitions=int(true_change.sum()), predicted_transitions=int(pred_change.sum()),
                matched=len(delays), unmatched_predicted=unmatched,
                unmatched_per_1000_adjacent_minutes=1000 * unmatched / max(1, int(adjacent.sum())),
                median_delay_min=float(np.median(delays)) if delays else None)


def evaluate(block, model, majority, threshold):
    times, symbols, x, y = block
    predictions = dict(model=model.predict(x), majority=np.full_like(y, majority),
                       rule=np.where(np.abs(x[:, 1]) >= threshold, np.sign(x[:, 1]), 0).astype(np.int8))
    return {name: dict(
        classification=classification_report(y, pred, labels=list(CLASSES), target_names=list(CLASSES.values()),
                                             output_dict=True, zero_division=0),
        confusion=confusion_matrix(y, pred, labels=list(CLASSES)).tolist(),
        dynamics=dynamics(times, symbols, y, pred)) for name, pred in predictions.items()}


def run(zip_path, out, cfg):
    edges = [int(datetime.fromisoformat(cfg[key]).timestamp() * 1000)
             for key in ("validation_start_utc", "test_start_utc")]
    paths_by_symbol = defaultdict(list)
    manifest, per_symbol, groups = [], {}, defaultdict(list)
    selected_window = None
    with ZipFile(zip_path) as archive:
        checksums = {}
        for line in archive.read("manifests/2026-10-sha256sums.txt").decode().splitlines():
            digest, path = line.split(maxsplit=1)
            checksums[path.lstrip("*").removeprefix("./")] = digest
        csv_paths = sorted(p for p in archive.namelist() if p.startswith("raw/") and p.endswith(".csv"))
        if set(csv_paths) != set(checksums) or len(csv_paths) != len(checksums):
            raise ValueError("archive CSV inventory differs from manifest")
        for path in csv_paths:
            paths_by_symbol[PurePosixPath(path).stem].append(path)
        for symbol_number, (symbol, paths) in enumerate(sorted(paths_by_symbol.items())):
            audit = Counter()
            times, bars = read_symbol(archive, paths, checksums, symbol, manifest, audit)
            per_symbol[symbol] = dict(audit)
            for split, ends, x, y in make_samples(times, bars, edges, cfg, audit):
                if len(y):
                    groups[split].append((ends, np.full(len(y), symbol_number, np.int16), x, y))
                if split == 2 and len(y) and selected_window is None:
                    index = np.searchsorted(times, ends[-1])
                    selected_window = (symbol, times[index-63:index+1], bars[index-63:index+1], x[-1])
            per_symbol[symbol].update(audit)
    blocks = {}
    for split in range(3):
        blocks[split] = tuple(np.concatenate(chunks) for chunks in zip(*groups.pop(split)))
    _, _, x, y = blocks[0]
    counts = Counter(map(int, y))
    majority = counts.most_common(1)[0][0]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=0))
    model.fit(x, y)
    out.mkdir(parents=True, exist_ok=True)
    with zip_path.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    code = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("october.py", "core.py", "infer.py")}
    info = dict(config=cfg, source_sha256=source_hash, code_sha256=code, sklearn=sklearn.__version__,
                schema=SCHEMA, classes=CLASSES, feature_indices=INDICES,
                features=[FEATURES[i] for i in INDICES])
    version = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    artifact = out / "model.joblib"
    joblib.dump(dict(model=model, version=version, schema=SCHEMA, feature_indices=INDICES), artifact)
    dump(out / "model-manifest.json", dict(info, version=version))
    dump(out / "dataset-manifest.json", dict(archive_sha256=source_hash, files=manifest))
    dump(out / "feature-schema.json", dict(version=SCHEMA, input_columns=COLUMNS, used_features=info["features"]))
    dump(out / "label-definition.json", dict(horizon_bars=cfg["horizon"], deadband=cfg["deadband"],
         persistence=cfg["persistence"], available_after_bars=cfg["horizon"],
         classes=CLASSES, gaps="exclude", ambiguous="neutral"))
    total = sum((Counter(item) for item in per_symbol.values()), Counter())
    names = ("train", "validation", "test")
    dump(out / "audit.json", dict(totals=total, symbols=per_symbol,
         splits={name: dict(Counter(map(int, blocks[i][3]))) for i, name in enumerate(names)}))
    dump(out / "evaluation.json", {names[i]: evaluate(blocks[i], model, majority, cfg["rule_threshold"])
                                  for i in (1, 2)})
    symbol, times, window, vector = selected_window
    now = int(times[-1])
    item = dict(symbol=symbol, state="READY", pointCount=LOOKBACK, windowStartTimestamp=int(times[0]),
                windowEndTimestamp=now, timestamps=times.tolist(), features=window.tolist())
    envelope = dict(timeframe="1m", lookbackSteps=LOOKBACK, featureColumns=COLUMNS, generatedAt=now, items=[item])
    report = {}
    import tempfile
    with tempfile.TemporaryDirectory() as scratch:
        receiver = Path(scratch) / "receiver.sqlite"
        service = Inference(artifact, Receiver(receiver))
        result, = service.process(envelope, now)
        np.testing.assert_allclose(list(result["probabilities"].values()), model.predict_proba(vector[None])[0])
        assert result["windowEndTimestamp"] == now
        assert Inference(artifact, Receiver(receiver)).process(envelope, now)[0]["status"] == "DUPLICATE"
        report = {key: result[key] for key in ("status", "direction", "confidence", "model_version")}
        report["feature_prediction_parity"] = "passed"
        report["duplicate_after_restart"] = "passed"
    dump(out / "replay-check.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config", type=Path, default=Path("october-config.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.out, json.loads(args.config.read_text()))
