"""Локальный HTTP-получатель. Никаких внешних отправок."""
import json,os,sqlite3,time,hashlib
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from ms_feed import ROOT
from ms_engine import check,CONTRACT,MIN,valid_symbol

def log(event,**fields):
    print(json.dumps(dict(time_ms=time.time_ns()//1000000,event=event,**fields)),flush=True)

def load_models(folder,profile):
    from ms_stack import Stack
    from ms_decision import Decision
    spec=json.loads((folder/'release.json').read_bytes())
    if spec['schema']!=CONTRACT or spec['release']!=os.getenv('MS_RELEASE','2026.12.18'):
        raise ValueError('VERSION')
    for name in ['dec20.joblib','decision.joblib','tf.joblib']:
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=spec['files'][name]:
            raise ValueError('CHECKSUM')
    if profile=='decision':
        model=Decision(folder/'decision.joblib',folder/'dec20.joblib')
    elif profile=='stack':
        model=Stack(folder/'dec20.joblib')
    else: raise ValueError('PROFILE')
    if model.version!=spec[profile] or len(model.bundles)!=2:
        raise ValueError('VERSION')
    fixture=json.loads((ROOT/'examples.json').read_bytes())
    env=fixture['input']
    result=model.predict(env,env['items'][0],fixture['success']['receivedAt'])
    model.last.clear()
    if result['status']!='OK': raise ValueError('SELFTEST')
    from ms_tf import load_tf
    tf=load_tf(folder/'tf.joblib')
    if tf['version']!=spec['tf']: raise ValueError('VERSION')
    return model,tf,spec

class Runtime:
    def __init__(self,folder,state,profile):
        self.profile=profile
        self.ready=False
        self.error='LOADING'
        self.db=None
        try:
            self.model,self.tf,self.spec=load_models(folder,profile)
            state.mkdir(parents=True,exist_ok=True)
            self.db=sqlite3.connect(state/'inference.sqlite',timeout=10,check_same_thread=False)
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('CREATE TABLE IF NOT EXISTS delivered (id TEXT PRIMARY KEY, version TEXT, symbol TEXT, stamp INTEGER, payload TEXT)')
            self.db.execute('CREATE INDEX IF NOT EXISTS history ON delivered(version,symbol,stamp)')
            from ms_tf import initialize
            initialize(self.db)
            self.db.commit()
            self.ready=True
            self.error=None
        except Exception as exc:
            self.error=str(exc) if str(exc) in ('VERSION','CHECKSUM','PROFILE','SELFTEST') else type(exc).__name__
        log('startup',ready=self.ready,profile=profile,error=self.error)

    def close(self):
        if self.db: self.db.close()

    def predict(self,env,item,now):
        return self.predict_many(env,[item],now)[0]

    def predict_many(self,env,items,now):
        # Один HTTP-ответ — одна транзакция. При сбое в конце пакета повтор
        # не должен потерять ответы ранее обработанных элементов.
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            return [self._predict(env,item,now) for item in items]

    def _predict(self,env,item,now):
        err=check(env,item,now)
        if err: return {'status':err}
        s,t=item['symbol'],item['windowEndTimestamp']
        v=self.model.version
        from ms_tf import ingest
        prev=self.db.execute('SELECT max(stamp) FROM delivered WHERE version=? AND symbol=?',(v,s)).fetchone()[0]
        if prev is not None and t<=prev:
            return {'status':'DUPLICATE' if t==prev else 'OUT_OF_ORDER'}
        self.model.last.clear()
        result=self.model.predict(env,item,now)
        if result['status']!='OK': return result
        ingest(self.db,s,[(t+(j-63)*MIN,*r) for j,r in enumerate(item['features'])],now)
        self.db.execute('INSERT INTO delivered VALUES (?,?,?,?,?)',
            (result['processing_id'],v,s,t,json.dumps(result,allow_nan=False)))
        return result

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def log_message(self,*args): pass
    def send_json(self,code,body):
        raw=json.dumps(body,allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        rt=self.server.rt
        if self.path=='/health': return self.send_json(200,{'status':'alive'})
        if self.path=='/ready':
            return self.send_json(200 if rt.ready else 503,dict(ready=rt.ready,error=rt.error,
               profile=rt.profile,version=rt.model.version if rt.ready else None,
               release=rt.spec['release'] if rt.ready else None,
               timeframes=list(rt.tf['models']) if rt.ready else []))
        self.send_json(404,{'status':'UNKNOWN_ROUTE'})
    def do_POST(self):
        rt=self.server.rt
        if self.path not in ('/predict','/timeframe'): return self.send_json(404,{'status':'UNKNOWN_ROUTE'})
        if not rt.ready: return self.send_json(503,{'status':'NOT_READY'})
        start=time.monotonic()
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=2000000: return self.send_json(413,{'status':'INVALID_SIZE'})
            raw=self.rfile.read(n)
            if len(raw)!=n: raise ValueError()
            env=json.loads(raw)
            if not isinstance(env,dict): raise ValueError()
            if self.path=='/timeframe':
                from ms_tf import online,STEPS
                if not valid_symbol(env.get('symbol')) or env.get('timeframe') not in STEPS: raise ValueError()
            elif not isinstance(env.get('items'),list) or len(env['items'])>256: raise ValueError()
        except (ValueError,TypeError,OverflowError,RecursionError):
            return self.send_json(400,{'status':'BAD_INPUT'})
        except (TimeoutError,ConnectionError):
            self.close_connection=True
            return
        try:
            now=time.time_ns()//1000000
            if self.path=='/timeframe':
                results=[online(rt.db,rt.tf,env['symbol'],env['timeframe'],now)]
            else:
                results=rt.predict_many(env,env['items'],now)
        except Exception as ex:
            log('failure',error=type(ex).__name__)
            return self.send_json(503,{'status':'INFERENCE_FAILED'})
        try:
            self.send_json(200,results)
            log('inference',route=self.path,count=len(results),ok=sum(r['status']=='OK' for r in results),
                statuses=sorted({r['status'] for r in results}),elapsed_ms=round((time.monotonic()-start)*1000,1))
        except (TimeoutError,ConnectionError):
            log('client_disconnected',route=self.path)

if __name__=='__main__':
    runtime=Runtime(Path(os.getenv('MS_MODELS',ROOT/'artifacts')),
        Path(os.getenv('MS_STATE',ROOT/'private_live/service')),os.getenv('MS_PROFILE','decision'))
    server=HTTPServer((os.getenv('MS_BIND','127.0.0.1'),int(os.getenv('MS_PORT','8770'))),Handler)
    server.rt=runtime
    try: server.serve_forever()
    finally: runtime.close();server.server_close()
