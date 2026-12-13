"""Offline and causal online replay of a classic 1m direction classifier."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import joblib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import classification_report, confusion_matrix

from core import CLASSES, LOOKBACK, MINUTE, SCHEMA, features
from october import dynamics, make_samples, read_symbol
from train import dump

CONFIRMATIONS = (1, 2, 3, 5, 8, 13, 21, 34)
DIRECTION_CODES = list(CLASSES)


def confirmed_states(raw, times, symbols, confirmations):
    """Emit a new state at the bar that completes a run; reset to neutral on gaps."""
    if not len(raw):
        return raw.copy()
    reset = np.r_[True, (np.diff(times) != MINUTE) | (symbols[1:] != symbols[:-1])]
    run_start = reset | np.r_[True, raw[1:] != raw[:-1]]
    indices = np.arange(len(raw))
    last_start = np.maximum.accumulate(np.where(run_start, indices, 0))
    confirmed = indices - last_start + 1 == confirmations
    update = np.maximum.accumulate(np.where(confirmed | reset, indices, 0))
    return np.where(confirmed[update], raw[update], 0).astype(np.int8)


def archive_content(archive):
    checksums = {}
    for line in archive.read("manifests/2026-10-sha256sums.txt").decode().splitlines():
        digest, member = line.split(maxsplit=1)
        checksums[member.lstrip("*").removeprefix("./")] = digest
    paths = sorted(name for name in archive.namelist() if name.startswith("raw/") and name.endswith(".csv"))
    if set(paths) != set(checksums) or len(checksums) != len(paths):
        raise ValueError("archive CSV inventory differs from manifest")
    return checksums, paths


def select_model(path):
    bundle = joblib.load(path)
    if bundle["schema"] != SCHEMA or set(bundle["model"].classes_) != set(CLASSES):
        raise ValueError("incompatible model bundle")
    return bundle


def collect_validation(archive_path, cfg, bundle):
    low, high = (datetime.fromisoformat(cfg[key]) for key in ("validation_start_utc", "test_start_utc"))
    edges = [int(value.timestamp() * 1000) for value in (low, high)]
    by_symbol = defaultdict(list)
    manifest, blocks = [], []
    with ZipFile(archive_path) as archive:
        checksums, paths = archive_content(archive)
        for path in paths:
            member = PurePosixPath(path)
            if low.date().isoformat() <= member.parent.name < high.date().isoformat():
                by_symbol[member.stem].append(path)
        for idx, (symbol, files) in enumerate(sorted(by_symbol.items())):
            times, bars = read_symbol(archive, files, checksums, symbol, manifest, Counter())
            if np.any((times < edges[0]) | (times >= edges[1])):
                raise ValueError("unexpected date of a bar in validation")
            for split, ends, x, truth in make_samples(times, bars, edges, cfg, Counter()):
                if split == 1 and len(truth):
                    raw = bundle["model"].predict(x).astype(np.int8)
                    rule = np.where(np.abs(x[:, 1]) >= cfg["rule_threshold"], np.sign(x[:, 1]), 0).astype(np.int8)
                    blocks.append((ends, np.full(len(ends), idx, np.int32), truth, raw, rule))
    if not blocks:
        raise ValueError("no validation examples")
    times, symbols, truth, raw, rule = (np.concatenate(parts) for parts in zip(*blocks))
    return times, symbols, truth, raw, rule, manifest


def score(times, symbols, truth, prediction):
    classification = classification_report(truth, prediction, labels=DIRECTION_CODES,
        target_names=list(CLASSES.values()), output_dict=True, zero_division=0)
    return dict(classification=classification,
                confusion=confusion_matrix(truth, prediction, labels=DIRECTION_CODES).tolist(),
                dynamics=dynamics(times, symbols, truth, prediction))


def evaluate(archive, model_path, cfg, out):
    bundle = select_model(model_path)
    times, symbols, truth, raw, rule, manifest = collect_validation(archive, cfg, bundle)
    majority = np.zeros_like(truth)  # NEUTRAL is the most frequent class in the audited train block.
    results = {"majority": score(times, symbols, truth, majority),
               "rule": score(times, symbols, truth, rule)}
    for n in CONFIRMATIONS:
        prediction = confirmed_states(raw, times, symbols, n)
        results[f"confirm_{n}"] = score(times, symbols, truth, prediction)
    key = "unmatched_per_1000_adjacent_minutes"
    limit = results["rule"]["dynamics"][key]
    eligible = [n for n in CONFIRMATIONS if results[f"confirm_{n}"]["dynamics"][key] <= limit]
    if eligible:
        chosen = max(eligible, key=lambda n: results[f"confirm_{n}"]["classification"]["macro avg"]["f1-score"])
    else:
        chosen = min(CONFIRMATIONS, key=lambda n: results[f"confirm_{n}"]["dynamics"][key])
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "validation.json", dict(start=cfg["validation_start_utc"], end_exclusive=cfg["test_start_utc"],
         samples=len(truth), label_counts=dict(Counter(map(int, truth))), selected=chosen,
         rule_transition_limit=limit, within_limit=bool(eligible), results=results))
    dump(out / "prototype-config.json", dict(confirmations=chosen, model_version=bundle["version"],
         schema=SCHEMA, model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
         timestamp="assumed_bar_close_utc_ms", initial_state="NEUTRAL", gap_behavior="reset"))
    dump(out / "validation-manifest.json", manifest)


def replay(archive_path, model_path, config, member):
    bundle = select_model(model_path)
    if (hashlib.sha256(model_path.read_bytes()).hexdigest() != config["model_sha256"]
            or bundle["version"] != config["model_version"]):
        raise ValueError("configuration and model version do not match")
    symbol = PurePosixPath(member).stem
    manifest = []
    audit = Counter()
    with ZipFile(archive_path) as archive:
        checksums, paths = archive_content(archive)
        if member not in paths:
            raise ValueError("unknown archive CSV")
        times, bars = read_symbol(archive, [member], checksums, symbol, manifest, audit)
    if len(times) < LOOKBACK or audit["invalid_timestamp"] or times[-1] != manifest[0]["end_ms"]:
        return dict(symbol=symbol, status="NOT_READY")
    gaps = np.r_[0, np.cumsum(np.diff(times) != MINUTE)]
    ready = gaps[LOOKBACK-1:] == gaps[:len(times)-LOOKBACK+1]
    ends = np.flatnonzero(ready) + LOOKBACK-1
    if not len(ends) or ends[-1] != len(times)-1:
        return dict(symbol=symbol, status="NOT_READY")
    windows = sliding_window_view(bars, LOOKBACK, axis=0).swapaxes(1, 2)[ready]
    x = features(windows)[:, bundle["feature_indices"]]
    model = bundle["model"]
    probabilities = model.predict_proba(x)
    raw = model.classes_[np.argmax(probabilities, axis=1)]
    states = confirmed_states(raw, times[ends], np.zeros(len(ends)), config["confirmations"])
    state = int(states[-1])
    raw_state = int(raw[-1])
    return dict(symbol=symbol, timeframe="1m", status="READY",
                window_end_timestamp_ms=int(times[ends[-1]]), direction=CLASSES[state],
                raw_direction=CLASSES[raw_state], confirmations=config["confirmations"],
                raw_model_probabilities={CLASSES[int(cls)]: float(p) for cls,p in zip(model.classes_,probabilities[-1])},
                model_version=bundle["version"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    options = parser.add_subparsers(dest="command", required=True)
    validate = options.add_parser("evaluate")
    validate.add_argument("--config", type=Path, default=Path("october-config.json"))
    validate.add_argument("--out", type=Path, required=True)
    demo = options.add_parser("replay")
    demo.add_argument("--config", type=Path, required=True)
    demo.add_argument("--member", required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.command == "evaluate":
        evaluate(args.archive, args.model, cfg, args.out)
    else:
        print(json.dumps(replay(args.archive, args.model, cfg, args.member), indent=2))
