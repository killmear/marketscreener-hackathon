"""Synthetic fixture and loopback HTTP smoke check for both input formats."""
import tempfile
from pathlib import Path

from deployment.smoke import serve
from src.demo import fixture
from src.service.unified import create_app

NOW = 1790902810000


def packet(now=NOW, symbol="DEMO"):
    data = fixture(now, symbol)
    data["contractVersion"] = "model-window-64x6-v1"
    item = data["items"][0]
    for name in ("pointCount", "timestamps", "pointSymbols", "closed"):
        del item[name]
    item.update(pointsCollected=64, expectedPoints=64)
    return data


def main():
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(db=Path(tmp)/"demo.sqlite", clock=lambda: NOW)
        with serve(None, app=app, level="warning") as client:
            for i, url in enumerate(("/predict", "/v1/windows")):
                for make in (fixture, packet):
                    body = make(NOW, f"DEMO{i}_{make.__name__}")
                    result = client.post(url, json=body)
                    assert result.status_code == 200 and result.json()["items"][0]["status"] == "OK", result.text
                    print(url, make.__name__, "OK")


if __name__ == "__main__":
    main()
