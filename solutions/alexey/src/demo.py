"""Synthetic fixtures only. No requests outside local TestClient."""
import time
import json
import sys
import tempfile
from pathlib import Path
from fastapi.testclient import TestClient
from src.service.app import create_app
from src.common import ROOT, COLS, MIN, write


def fixture(now, symbol="DEMO"):
    # Synthetic timestamps belong only to the fixture producer.
    start = now//MIN*MIN-64*MIN
    points = [start+i*MIN for i in range(64)]
    rows = [[0.001*i,100.+i*.01,100.02+i*.01,99.99+i*.01,100.01+i*.01,1000.+i]
            for i in range(64)]
    return dict(timeframe="1m",lookbackSteps=64,featureColumns=COLS.copy(),generatedAt=now,
                items=[dict(symbol=symbol,state="READY",reason=None,pointCount=64,
                            windowStartTimestamp=points[0],windowEndTimestamp=points[-1],
                            timestamps=points,pointSymbols=[symbol]*64,closed=[True]*64,features=rows)])


def demo():
    now = 1790902810000
    payload = fixture(now)
    with tempfile.TemporaryDirectory() as td:
        db = Path(td)/"test.sqlite"
        with TestClient(create_app(db=db,clock=lambda:now)) as c:
            print("ready",c.get("/ready").json())
            output = c.post("/predict",json=payload).json()
            assert output["items"][0]["status"]=="OK",output
            print(json.dumps(output,indent=2))
        with TestClient(create_app(db=db,clock=lambda:now)) as c:
            repeat = c.post("/predict",json=payload).json()
            assert repeat["items"][0]["reason"]=="DUPLICATE"
            print("restart", repeat)
            for reason,change in [("WARMUP",dict(state="WARMUP")),("STALE",{}),
                                   ("GAP_OR_DUPLICATE",{})]:
                case = fixture(now-180000 if reason=="STALE" else now)
                case["items"][0].update(change)
                if reason.startswith("GAP"):
                    case["items"][0]["timestamps"][23] += MIN
                result = c.post("/predict",json=case).json()["items"][0]
                assert result["reason"]==reason and "direction" not in result
                print(result)
        if "--save" in sys.argv:
            write(ROOT/"fixtures/ready.json",payload)
            write(ROOT/"fixtures/result.json",output)


if __name__=="__main__":
    if "--fresh" in sys.argv:
        print(json.dumps(fixture(time.time_ns()//1000000)))
    else:
        demo()
