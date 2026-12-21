"""Read the static October delivery only. Check integrity before preparing arrays."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import psutil
from src.common import CFG, COLS, MIN, M, DATA, write, digest, valid

FIELDS = ["timestamp", "symbol", *COLS, "signal_barrier"]


def project(df, symbol):
    # Explicit allowlist. No row selection on the audit field.
    if not df.symbol.eq(symbol).all():
        raise ValueError(f"Unexpected symbol in {symbol}")
    return df[["timestamp", *COLS]].to_numpy(dtype=np.float64)


def main(root):
    ref = root / "manifests/2026-10-sha256sums.txt"
    hashes = {p: h for h, p in (line.split(maxsplit=1) for line in ref.read_text().splitlines())}
    paths = sorted((root / "raw").rglob("*.csv"))
    if set(hashes) != {p.relative_to(root).as_posix() for p in paths} or not paths:
        raise ValueError("Inventory mismatch")
    out = DATA / "processed"
    out.mkdir(exist_ok=True, parents=True)
    files, arrays, stats, missing = [], defaultdict(list), Counter(), Counter()
    types = defaultdict(set)
    days = Counter()
    proc = psutil.Process()
    peak = 0
    for i, p in enumerate(paths):
        path = p.relative_to(root).as_posix()
        raw = p.read_bytes()
        checksum = sha256(raw).hexdigest()
        if checksum != hashes[path]:
            raise ValueError("SHA-256 mismatch " + path)
        df = pd.read_csv(BytesIO(raw), dtype={"symbol": str}, float_precision="round_trip",
                         keep_default_na=False, na_values=[""])
        if list(df) != FIELDS:
            write(M / "schema-error.json", {"path": path, "actual": list(df)})
            raise ValueError("Unexpected columns " + path)
        for k, dtype in df.dtypes.items():
            types[k].add(str(dtype))
        missing.update(df.isna().sum().to_dict())
        x = project(df, p.stem)
        t = x[:, 0]
        day = p.parent.name
        start = pd.Timestamp(day, tz="UTC").value // 1000000
        if not (np.isfinite(t) & (t % MIN == 0) & (t >= start) & (t < start+1440*MIN)).all():
            raise ValueError("Invalid timestamp " + path)
        days[day] += 1
        gaps = np.diff(np.unique(t)) // MIN - 1
        lost = int(gaps.sum())
        stats.update(rows=len(t), internal_missing=lost, files_with_gaps=int(lost > 0),
                     internal_breaks=int((gaps > 0).sum()), out_of_order=int((np.diff(t)<0).sum()),
                     duplicates=len(t)-len(np.unique(t)), invalid=int((~valid(x[:, 1:])).sum()),
                     zero_volume=int((x[:, 6]==0).sum()), flat=int((x[:, 3]==x[:, 4]).sum()))
        files.append(dict(path=path, bytes=len(raw), sha256=checksum, rows=len(t),
                          min_ms=int(t.min()), max_ms=int(t.max()), missing=lost))
        arrays[p.stem].append(x)
        if i % 500 == 0:
            print(i, path, flush=True)
        peak = max(peak, proc.memory_info().rss)
    symbols = {}
    total_bytes = sum(f["bytes"] for f in files)
    for symbol, parts in sorted(arrays.items()):
        x = np.concatenate(parts)
        x = x[np.argsort(x[:, 0], kind="stable")]
        dt = np.diff(x[:, 0])
        ok = valid(x[:, 1:])
        pair = (dt == MIN) & ok[1:] & ok[:-1]
        stats["large_return"] += int((abs(x[1:, 5][pair]/x[:-1, 5][pair]-1) > .10).sum())
        v = x[ok, 6]
        median = np.median(v[v > 0]) if (v > 0).any() else 0
        stats["large_volume"] += int((v > 100*median).sum())
        stats["breaks"] += int((dt > MIN).sum())
        stats["missing_in_span"] += int(np.maximum(dt//MIN-1, 0).sum())
        file = out / (symbol + ".npy")
        np.save(file, x)
        symbols[symbol] = dict(rows=len(x), start=int(x[0, 0]), end=int(x[-1, 0]),
                               breaks=int((dt>MIN).sum()), processed_sha256=digest(file))
    peak = max(peak, proc.memory_info().rss)
    write(M / "dataset-manifest.json", dict(dataset=CFG["dataset"], source="static daily CSV",
          version="audit-v1", audit_sha256=digest(Path(__file__)), checksums_sha256=digest(ref),
          metadata={f.name:digest(f) for f in [root/"README.md", *sorted((root/"manifests").glob("*"))] if f.is_file()},
          bytes=total_bytes, days=days, symbols=symbols, stats=stats, nulls=missing,
          types={k:sorted(v) for k,v in types.items()}, files=files))
    write(M / "audit-runtime.json", {"peak_rss_bytes":getattr(proc.memory_info(), "peak_wset", peak)})
    print(stats, missing, types, peak)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
