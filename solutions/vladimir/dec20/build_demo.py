"""Build the portable demo from synthetic candles only."""
import json
from pathlib import Path


def public_sample(result):
    """Keep only synthetic chart inputs. Exclude local rank tables and live metadata."""
    if result.get("symbol") != "DEMO" or result.get("symbols") != ["DEMO"]:
        raise ValueError("Only DEMO candles are allowed in the portable file")
    if result.get("src", "demo") != "demo" or not result.get("bars"):
        raise ValueError("Invalid demo source")
    fields = ("symbol", "symbols", "bars", "length", "step", "thresholds")
    return dict({k: result[k] for k in fields}, src="demo", record=False, archive=False)


def generate_sample():
    from dashboard import STEPS, payload

    sample = {}
    for tf in STEPS:
        result = payload("demo", "DEMO", tf, None)
        sample[tf] = result
    return sample


def build(reuse=False):
    root = Path(__file__).resolve().parent
    if reuse:
        old = (root / "MarketScreener.html").read_text(encoding="utf-8-sig")
        marker = '<script id="sample" type="application/json">'
        sample = json.loads(old.split(marker, 1)[1].split("</script>", 1)[0])
    else:
        sample = generate_sample()
    data = json.dumps({tf: public_sample(v) for tf, v in sample.items()},
                      separators=(",", ":"), allow_nan=False)
    if "<" in data:
        raise ValueError("Unexpected markup in DEMO")
    template = (root / "dashboard.html").read_text(encoding="utf-8-sig")
    script = (root / "dashboard.js").read_text(encoding="utf-8-sig")
    marker = '<script src="/dashboard.js"></script>'
    assert template.count(marker) == 1
    page = template.replace(
        marker,
        '<script id="sample" type="application/json">' + data +
        '</script><script>' + script + '</script>',
    )
    page = page.replace("<title>", """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:"><title>""")
    (root / "MarketScreener.html").write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true",
                        help="Use embedded DEMO predictions without models or dependencies")
    build(parser.parse_args().reuse)
