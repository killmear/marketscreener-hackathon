"""Start a real ephemeral loopback HTTP server, test a restart, shut it down."""
import time
import socket
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
import httpx
import uvicorn
from src.service.app import create_app
from src.demo import fixture


@contextmanager
def serve(db,app=None,level="info"):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        url="http://127.0.0.1:"+str(sock.getsockname()[1])
        server=uvicorn.Server(uvicorn.Config(app if app is not None else create_app(db=db),host="127.0.0.1",log_level=level))
        t=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        t.start()
        try:
            for _ in range(200):
                if server.started: break
                time.sleep(.025)
            assert server.started
            with httpx.Client(base_url=url,trust_env=False,timeout=10) as c:
                yield c
        finally:
            server.should_exit=True
            t.join(timeout=10)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as td:
        db=Path(td)/"test.db"
        with serve(db) as c:
            assert c.get("/health").is_success and c.get("/ready").is_success
            body=fixture(time.time_ns()//1000000)
            r=c.post("/predict",json=body).json()["items"][0]
            print(r)
            assert r["status"]=="OK"
        with serve(db) as c:
            again=c.post("/predict",json=body).json()["items"][0]
            print(again)
            assert again["reason"]=="DUPLICATE" and again["processingId"]==r["processingId"]
