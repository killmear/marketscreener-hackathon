"""Compare direction candidates on training and validation dates only."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import CLASSES, COLUMNS, FEATURES, LOOKBACK, SCHEMA
from infer import Inference, Receiver
from october import INDICES, evaluate, make_samples, read_symbol
from train import dump


def check_replay(model_path, sample):
    symbol, times, bars, vector = sample
    now = int(times[-1])
    item = dict(symbol=symbol, state="READY", pointCount=LOOKBACK,
                windowStartTimestamp=int(times[0]), windowEndTimestamp=now,
                timestamps=times.tolist(), features=bars.tolist())
    envelope = dict(timeframe="1m", lookbackSteps=LOOKBACK, featureColumns=COLUMNS,
                    generatedAt=now, items=[item])
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "receiver.sqlite"
        service = Inference(model_path, Receiver(db))
        assert service.process(dict(envelope, items=[dict(item, state="WARMUP")]), now)[0]["status"] == "NOT_READY"
        assert service.process(dict(envelope, items=[dict(item, features=[])]), now)[0]["status"] == "INVALID"
        times_with_gap = item["timestamps"].copy()
        times_with_gap[1] = times_with_gap[0]
        assert service.process(dict(envelope, items=[dict(item, timestamps=times_with_gap)]), now)[0]["status"] == "GAP"
        assert service.process(envelope, now + 180_000)[0]["status"] == "STALE"
        event, = service.process(envelope, now)
        assert event["status"] == "OK" and event["windowEndTimestamp"] == now
        model = service.bundle["model"]
        np.testing.assert_allclose(list(event["probabilities"].values()), model.predict_proba(vector[None])[0])
        assert Inference(model_path, Receiver(db)).process(envelope, now)[0]["status"] == "DUPLICATE"
    return dict(feature_prediction_parity="passed", window_end_binding="passed",
                warmup="passed", invalid="passed", gap="passed", stale="passed",
                duplicate_after_restart="passed")


def run(archive_path, out, cfg):
    edges = [int(datetime.fromisoformat(cfg[key]).timestamp() * 1000)
             for key in ("validation_start_utc", "test_start_utc")]
    cutoff_date = cfg["test_start_utc"][:10]
    paths = defaultdict(list)
    manifest, training, validation = [], [], []
    replay = None
    with ZipFile(archive_path) as archive:
        checksums = {}
        for line in archive.read("manifests/2026-10-sha256sums.txt").decode().splitlines():
            digest, path = line.split(maxsplit=1)
            checksums[path.lstrip("*").removeprefix("./")] = digest
        for path in sorted(archive.namelist()):
            if path.startswith("raw/") and path.endswith(".csv"):
                csv_file = PurePosixPath(path)
                if csv_file.parent.name < cutoff_date:
                    paths[csv_file.stem].append(path)
        for idx, (symbol, files) in enumerate(sorted(paths.items())):
            times, bars = read_symbol(archive, files, checksums, symbol, manifest, Counter())
            if np.any(times >= edges[1]):
                raise ValueError(f"{symbol} contains timestamps after validation cutoff")
            for split, ends, x, y in make_samples(times, bars, edges, cfg, Counter()):
                if split == 0:
                    training.append((x, y))
                if split == 1 and len(y):
                    validation.append((ends, np.full(len(y), idx, np.int16), x, y))
                    if replay is None:
                        end = np.searchsorted(times, ends[-1])
                        replay = (symbol, times[end-63:end+1], bars[end-63:end+1], x[-1])
    train_x, train_y = (np.concatenate(parts) for parts in zip(*training))
    validation = tuple(np.concatenate(parts) for parts in zip(*validation))
    majority = Counter(map(int, train_y)).most_common(1)[0][0]
    candidates = {
        "logistic_balanced": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=500, random_state=0)),
        "hist_gradient_balanced": HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=100, max_leaf_nodes=15,
            early_stopping=False, random_state=0),
    }
    # For this checkpoint, apply the same deterministic subsample to both candidates.
    stride = 4
    scores, fitted = {}, {}
    for name, candidate in candidates.items():
        candidate.fit(train_x[::stride], train_y[::stride])
        predictions = candidate.predict(validation[2])
        scores[name] = f1_score(validation[3], predictions, average="macro", labels=list(CLASSES))
        fitted[name] = candidate
    selected = max(scores, key=scores.get)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, candidate in fitted.items():
        evaluation = evaluate(validation, candidate, majority, cfg["rule_threshold"])
        results[name] = evaluation["model"]
    results.update({name: evaluation[name] for name in ("majority", "rule")})
    dump(out / "validation.json", dict(selected=selected, scores=scores, results=results,
         train_total=len(train_y), train_used=len(train_y[::stride]), validation_total=len(validation[3])))
    code = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("checkpoint.py", "october.py", "core.py", "infer.py", "train.py")}
    info = dict(config=cfg, code_sha256=code, selected=selected, stride=stride, features=[
        FEATURES[i] for i in INDICES], classes=CLASSES, schema=SCHEMA, estimator=fitted[selected].get_params(deep=False)
        if selected == "hist_gradient_balanced" else {"name": "LogisticRegression", "class_weight": "balanced"})
    identity = dict(info, input_sha256=[item["sha256"] for item in manifest])
    version = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    artifact = out / "candidate.joblib"
    joblib.dump(dict(model=fitted[selected], version=version, feature_indices=INDICES, schema=SCHEMA), artifact)
    dump(out / "candidate-manifest.json", dict(info, version=version))
    dump(out / "dataset-manifest.json", manifest)
    dump(out / "replay.json", check_replay(artifact, replay))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("october-config.json"))
    args = parser.parse_args()
    run(args.archive, args.out, json.loads(args.config.read_text()))
