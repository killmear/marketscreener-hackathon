"""Local MarketScreener viewer."""
import json, time, io, re, threading, functools, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from ms_feed import ROOT, DATA, snapshot
from ms_tf import STEPS, HISTORY, FIELDS, aggregate, vectors, threadpool_limits
from ms_engine import EVENT, STATE, MIN, choice, liquid_windows, valid_probabilities, check
from ms_decision import ACTIONS, actions, features
from ms_service import load_models
import pandas as pd
import numpy as np

lock = threading.Lock()
model, tf_artifact, release = load_models(ROOT/'artifacts', 'decision')
tf_models = tf_artifact['models']
PORT = int(os.getenv('MS_DASHBOARD_PORT','8780'))
live_updates = set()
feed_empty = True
archive = sorted({f.stem.split('_')[-1] for f in (DATA/'tf_source').glob('*.csv') if re.fullmatch('[A-Z0-9]+', f.stem.split('_')[-1])})
record, stream = {}, {}
last_fetch = 0
rank_file = ROOT/'rank-reference.json'
rank_reference = json.loads(rank_file.read_bytes()) if rank_file.exists() else None
if rank_reference and (rank_reference['model']!=model.version or len(rank_reference['cut'])!=100
        or not np.isfinite(rank_reference['cut']).all() or min(np.diff(rank_reference['cut']))<0):
    raise ValueError('INVALID_RANK_REFERENCE')

def add(store, item, result=None):
    rows = store.setdefault(item['symbol'], {})
    end = item['windowEndTimestamp']
    for i, (_,o,h,l,c,v) in enumerate(item['features']):
        t = end-(63-i)*MIN
        rows.setdefault(t, [t,o,h,l,c,v,None])
    if result and result['status']=='OK' and not rows[end][-1]:
        r = result
        rows[end][-1] = [EVENT.index(r['predicted_turn_event'])-1, STATE.index(r['predicted_turn_state'])-1,
            r['paperSide'], [r['event_probabilities'][k] for k in EVENT],
            [r['state_probabilities'][k] for k in STATE],
            [r['decision_probabilities'][k] for k in ACTIONS],
            r['skip_reason'],r['receivedAt']]

def read_record():
    path = DATA/'decision-receipts.json'
    if not path.exists(): return
    for r in sorted(json.loads(path.read_bytes()), key=lambda x:x['receivedAt']):
        if r.get('model_version') != model.version or r.get('status') != 'OK':
            continue
        f = DATA/(str(int(r['receivedAt']))+'.json')
        if not f.exists(): continue
        env=json.loads(f.read_bytes())
        for item in env['items']:
            if (item.get('symbol')==r['symbol'] and item.get('windowEndTimestamp')==r['windowEndTimestamp']
                    and check(env,item,r['receivedAt']) is None):
                add(record,item,r)

def live():
    global last_fetch, feed_empty
    if time.monotonic()-last_fetch <= 30 and last_fetch:
        return
    now,env = snapshot()
    live_updates.clear()
    feed_empty = not env['items']
    for item in env['items']:
        result=model.predict(env,item,now)
        if result['status']!='OK': continue
        add(stream,item,result)
        live_updates.add(result['symbol'])
    last_fetch=time.monotonic()
    for rows in stream.values():
        for t in sorted(rows)[:-300]: del rows[t]

def compute(frame, tf):
    step, length = STEPS[tf]*MIN, HISTORY[tf]
    if frame.empty or frame.timestamp.duplicated().any(): raise ValueError('AMBIGUOUS_FILE')
    g = aggregate(frame,STEPS[tf],int(time.time()*1000))
    g = g[g.complete].tail(220+length-1)
    if g.empty: raise ValueError()
    rows = [list(row)+[None] for row in g[['timestamp','open','high','low','close','volume']].itertuples(index=False,name=None)]
    reasons = {}
    ix = []
    x = g[FIELDS[1:]].to_numpy(float)
    for i, row in enumerate(rows):
        if i < length-1: reason = 'WARMUP'
        elif row[0]-rows[i-length+1][0]!=step*(length-1): reason = 'GAP'
        elif not liquid_windows(x[i-length+1:i+1]): reason = 'LOW_LIQUIDITY'
        elif tf!='1m' and tf not in tf_models: reason = 'UNAVAILABLE'
        else:
            ix.append(i)
            continue
        reasons[str(int(row[0]))]=reason
    if not ix: return rows[-220:],reasons
    windows = np.stack([x[i-length+1:i+1] for i in ix])
    times = [rows[i][0] for i in ix]
    with threadpool_limits(limits=1):
        if tf=='1m':
            p,q = model.scores(windows,times)
            d = model.art['model'].predict_proba(features(p,q))
        else:
            z = vectors(windows)
            p,q = [m.predict_proba(z) for m in tf_models[tf]]

    for probs in ((p,q,d) if tf=='1m' else (p,q)):
        if len(probs)!=len(ix) or not all(valid_probabilities(row[None]) for row in probs):
            raise ValueError('INVALID_MODEL_OUTPUT')
    for j,i in enumerate(ix):
        if tf=='1m':
            a,b = int(choice(p[j],model.event_threshold)),int(choice(q[j],model.d['enter']))
            c = int(actions([a],d[j:j+1],model.art['threshold'])[0])
            reason = 'ZERO_VOLUME' if not rows[i][5] else 'NO_TURN' if not a else None if c else 'CONFLICT'
            rows[i][-1] = [a,b,0 if reason else c,p[j].tolist(),q[j].tolist(),d[j].tolist(),reason,times[j]+step]
        else:
            rows[i][-1] = [int(p[j].argmax())-1,int(q[j].argmax())-1,0,p[j].tolist(),q[j].tolist(),None,'TF',times[j]+step]
    return rows[-220:],reasons

@functools.lru_cache(32)
def history(s,tf):
    if s=='DEMO':
        rng=np.random.default_rng(42)
        n=1440*12
        c=100*np.exp(np.cumsum(rng.normal(0,.002,n)))
        o=np.r_[c[0],c[:-1]]
        frame=pd.DataFrame(dict(timestamp=1704067200000+np.arange(n)*MIN,rd_value=rng.normal(size=n),
            open=o,high=np.maximum(o,c)*1.001,low=np.minimum(o,c)*.999,close=c,volume=rng.uniform(10,100,n)))
    else:
        frame=pd.concat(pd.read_csv(f,usecols=FIELDS) for f in sorted((DATA/'tf_source').glob('*_'+s+'.csv')))
    return compute(frame,tf)

def payload(src,s,tf,raw):
    if src not in ('csv','record','live','archive','demo') or tf not in STEPS:
        return dict(error='Неверный источник или интервал.')
    if src in ('record','live') and tf!='1m':
        return dict(error='API и его запись доступны на интервале 1м.')
    reasons={}
    feed_status=None
    if src=='csv':
        frame=pd.read_csv(io.BytesIO(raw),dtype={'symbol':str},keep_default_na=False,nrows=100001)
        s='CSV'
        if 'symbol' in frame:
            s=str(frame.symbol.iloc[0])
            if frame.symbol.nunique()!=1 or not re.fullmatch('[A-Za-z0-9_-]{1,24}',s): raise ValueError()
        if len(frame)>100000 or frame.timestamp.duplicated().any(): raise ValueError()
        frame=frame[FIELDS].astype(float)
        if not np.isfinite(frame.timestamp).all() or (frame.timestamp<0).any(): raise ValueError()
        bars,reasons=compute(frame,tf)
        symbols=[s]
    elif src in ('record','live'):
        if src=='live': live()
        store=record if src=='record' else stream
        symbols=sorted(store,key=lambda k:-len(store[k]))
        if not symbols: return dict(error='Нет готовых окон API. Откройте запись или повторите позже.')
        if s not in store: s=symbols[0]
        bars=[store[s][t] for t in sorted(store[s])]
        if src=='live':
            feed_status='EMPTY' if feed_empty else 'UPDATED' if s in live_updates else 'NO_UPDATE'
    else:
        symbols=archive if src=='archive' else ['DEMO']
        if not symbols: return dict(error='Архив не загружен. Выберите учебные данные.')
        if s not in symbols: s='AKE' if 'AKE' in symbols else symbols[0]
        bars,reasons=history(s,tf)
    return dict(symbol=s,symbols=symbols,bars=bars,reasons=reasons,feedStatus=feed_status,
                rank=rank_reference if tf=='1m' else None,length=HISTORY[tf],step=STEPS[tf]*MIN,
                thresholds=[float(model.event_threshold),float(model.d['enter']),float(model.art['threshold'])])

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def send(self,data,typ):
        self.send_response(200)
        self.send_header('Content-Type',typ+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path=urlsplit(self.path)
        host=self.headers.get('Host')
        if host not in (f'127.0.0.1:{PORT}',f'localhost:{PORT}'): return self.send_error(403)
        if self.headers.get('Origin') not in (None,'http://'+host) or self.headers.get('Sec-Fetch-Site')=='cross-site' and path.path=='/data':
            return self.send_error(403)
        if path.path=='/': return self.send((ROOT/'dashboard.html').read_bytes(),'text/html')
        if path.path=='/dashboard.js': return self.send((ROOT/'dashboard.js').read_bytes(),'text/javascript')
        if path.path!='/data': return self.send_error(404)
        args=dict((k,v[0]) for k,v in parse_qs(path.query).items())
        src=args.get('src') or ('record' if record else 'demo')
        if (self.command=='POST') != (src=='csv'): return self.send_error(405)
        try:
            n=int(self.headers.get('Content-Length',0))
            if n>10000000 or n<0: raise ValueError()
            raw=self.rfile.read(n)
            with lock: result=payload(src,args.get('s'),args.get('tf','1m'),raw)
            data=json.dumps(dict(result,src=src,archive=bool(archive),record=bool(record)),allow_nan=False).encode()
        except Exception as exc:
            print(type(exc).__name__,flush=True)
            data=json.dumps(dict(error='Поток недоступен. Проверьте подключение и доступ к API.' if src=='live' else 'Нет полных свечей или неверный формат данных. Проверьте интервал и CSV.')).encode()
        self.send(data,'application/json')
    do_POST=do_GET

if __name__=='__main__':
    read_record()
    print(f'http://127.0.0.1:{PORT}/',len(record),flush=True)
    ThreadingHTTPServer(('127.0.0.1',PORT),Handler).serve_forever()
