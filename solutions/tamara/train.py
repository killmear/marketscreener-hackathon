import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import CLASSES, COLUMNS, FEATURES, LOOKBACK, MINUTE, SCHEMA, features, label, valid_bars


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_csv(paths):
    data = defaultdict(list)
    files = []
    audit = Counter()
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            if not set(["timestamp", "symbol", *COLUMNS]).issubset(columns):
                raise ValueError(f"{path}: missing required columns")
            file_times = []
            for row in reader:
                audit["rows"] += 1
                try:
                    ts = int(row["timestamp"])
                    symbol = row["symbol"].strip()
                    if not symbol or ts <= 0 or ts % MINUTE:
                        raise ValueError("invalid timestamp or symbol")
                except (ValueError, TypeError, AttributeError):
                    audit["invalid_key"] += 1
                    continue
                file_times.append(ts)
                try:
                    bar = np.array([float(row[name]) for name in COLUMNS])
                    if not valid_bars(bar[None, :]):
                        raise ValueError("invalid bar")
                except (ValueError, TypeError):
                    audit["invalid_bar"] += 1
                    bar = None
                data[symbol].append((ts, bar))
            files.append(dict(name=str(path), sha256=digest, bytes=path.stat().st_size,
                              columns=columns, rows_with_valid_key=len(file_times),
                              range_ms=[min(file_times), max(file_times)] if file_times else None))
    return data, files, audit


def samples(data, edges, cfg, audit):
    groups = defaultdict(list)
    horizon = cfg["horizon"]
    for symbol, rows in sorted(data.items()):
        counts = Counter(ts for ts, _ in rows)
        audit["duplicate_rows"] += sum(n for n in counts.values() if n > 1)
        audit["out_of_order_pairs"] += sum(a[0] > b[0] for a, b in zip(rows, rows[1:]))
        unique = sorted((ts, bar) for ts, bar in rows if counts[ts] == 1 and bar is not None)
        if not unique:
            continue
        times = np.array([ts for ts, _ in unique])
        bars = np.array([bar for _, bar in unique])
        gaps = np.r_[0, np.cumsum(np.diff(times) != MINUTE)]
        audit["gaps_between_valid_bars"] += int(gaps[-1])
        for end in range(LOOKBACK - 1, len(times) - horizon):
            start = end - LOOKBACK + 1
            future_end = end + horizon
            if gaps[start] != gaps[future_end]:
                audit["samples_crossing_gap"] += 1
                continue
            split = int(np.searchsorted(edges, times[end], side="right"))
            if split > 0 and times[start] < edges[split - 1]:
                audit["samples_crossing_boundary"] += 1
                continue
            if split < len(edges) and times[future_end] >= edges[split]:
                audit["samples_purged"] += 1
                continue
            target = int(label(bars[end:future_end + 1, 4], cfg["deadband"], cfg["persistence"]))
            groups[split].append((symbol, int(times[end]), features(bars[start:end + 1]), target))
    return groups


def metrics(rows, predictions):
    truth = [row[3] for row in rows]
    labels = list(CLASSES)
    report = classification_report(truth, predictions, labels=labels,
                                   target_names=list(CLASSES.values()), output_dict=True,
                                   zero_division=0)
    return dict(classification=report,
                confusion=confusion_matrix(truth, predictions, labels=labels).tolist())


def run(paths, out, cfg, final=False):
    edges = [cfg["validation_start_ms"], cfg["test_start_ms"]]
    if edges[0] >= edges[1]:
        raise ValueError("validation must start before test")
    data, files, audit = read_csv(paths)
    groups = samples(data, edges, cfg, audit)
    if any(not groups[i] for i in range(3)):
        raise ValueError(f"empty time split, sample counts: {dict((i, len(groups[i])) for i in range(3))}")
    train = groups[0]
    counts = Counter(row[3] for row in train)
    if set(counts) != set(CLASSES):
        raise ValueError(f"train must contain all classes: {counts}")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=0))
    model.fit(np.stack([row[2] for row in train]), [row[3] for row in train])
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema=SCHEMA, features=FEATURES, classes=CLASSES, config=cfg,
                    sklearn_version=sklearn.__version__, sources=[item["sha256"] for item in files])
    version = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    joblib.dump(dict(model=model, version=version, schema=SCHEMA), out / "model.joblib")
    dump(out / "model-manifest.json", dict(manifest, version=version))
    dump(out / "dataset-manifest.json", files)
    dump(out / "feature-schema.json", dict(version=SCHEMA, input_columns=COLUMNS, features=FEATURES))
    dump(out / "label-definition.json", dict(horizon_bars=cfg["horizon"], deadband=cfg["deadband"],
         persistence=cfg["persistence"], available_after_bars=cfg["horizon"],
         classes=CLASSES, gaps="exclude", ambiguous="neutral"))
    dump(out / "audit.json", dict(counters=audit, symbols={
        symbol: dict(rows=len(rows), range_ms=[min(ts for ts, _ in rows), max(ts for ts, _ in rows)])
        for symbol, rows in data.items()
    }, splits={name: dict(Counter(row[3] for row in groups[i]))
               for i, name in enumerate(("train", "validation", "test"))}))
    evaluation = {}
    for i, name in ([(1, "validation"), (2, "test")] if final else [(1, "validation")]):
        rows = groups[i]
        x = np.stack([row[2] for row in rows])
        threshold = cfg["rule_threshold"]
        rule = np.where(np.abs(x[:, 1]) >= threshold, np.sign(x[:, 1]), 0)
        evaluation[name] = dict(model=metrics(rows, model.predict(x)),
                                majority=metrics(rows, [counts.most_common(1)[0][0]] * len(rows)),
                                rule=metrics(rows, rule))
    dump(out / "evaluation.json", evaluation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final", action="store_true", help="evaluate on test after freezing the configuration")
    parser.add_argument("csv", type=Path, nargs="+")
    args = parser.parse_args()
    run(args.csv, args.out, json.loads(args.config.read_text()), final=args.final)
