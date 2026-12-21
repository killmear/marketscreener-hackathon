"""Boot two real HTTP listeners only on 127.0.0.1 with separate temporary databases."""
import os
os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import tempfile
from deployment.smoke import serve
from src.service.unified import create_app
from src.transport.outbox import mock_app
from src.showcase import series,history,envelope
from collections import Counter


def main(tmp):
    source=tmp/"source.sqlite"
    target=tmp/"target.sqlite"
    t,x=series(3900)
    n=64*60
    now=[int(t[n])]
    with serve(None,app=mock_app(target),level="warning") as receiver:
        def send(m):
            return receiver.post("/signals",json=m,headers={"Idempotency-Key":m["idempotencyKey"]}).status_code
        def factory():
            return create_app(db=source,clock=lambda:now[0],send=send)
        with serve(None,app=factory(),level="warning") as c:
            assert c.get("/v1/ready").is_success
            assert c.post("/v1/history",json=history(t[:n-64],x[:n-64])).is_success
            sent=[]
            for j in range(n,n+12):
                now[0]=int(t[j])
                body=envelope(t[j-64:j],x[j-64:j])
                r=c.post("/v1/windows",json=body).json()["items"][0]
                assert r["status"]=="OK",r
                sent.extend(r["results"])
            assert receiver.get("/signals").json()==sent
            counts=Counter(m["label"] for m in sent if m["kind"]=="decision")
            assert set(counts)=={"BUY","SELL","NO_SIGNAL"}
        with serve(None,app=factory(),level="warning") as c:
            r=c.post("/v1/windows",json=body).json()["items"][0]
            assert r["reason"]=="DUPLICATE"
            assert receiver.get("/signals").json()==sent
            print("HTTP receiver:",len(sent),"messages;",dict(counts),"restart:",r["reason"])


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        main(Path(d))
