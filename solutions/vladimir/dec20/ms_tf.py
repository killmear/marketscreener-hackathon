"""Единая агрегация закрытых минут по UTC для архива и потока."""
import hashlib
import json
import sqlite3
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from ms_engine import INPUT_COLUMNS,MIN,EVENT,STATE,valid,ROOT,liquid_windows,valid_symbol,valid_probabilities
from threadpoolctl import threadpool_limits

STEPS={'1m':1,'5m':5,'15m':15,'1h':60,'4h':240,'1D':1440}
FIELDS=['timestamp',*INPUT_COLUMNS]
SCHEMA='utc-ohlcv-rd-v1'
HISTORY={tf:64 for tf in STEPS}
HISTORY.update({'4h':24,'1D':4})
HORIZON={tf:10 for tf in STEPS}
HORIZON['1D']=3

def aggregate(frame,minutes,now):
    if not len(frame): return pd.DataFrame()
    f=frame.sort_values('timestamp').copy()
    if not valid(f[INPUT_COLUMNS].to_numpy(float)).all(): raise ValueError('INVALID_BARS')
    if (f.timestamp%MIN!=0).any(): raise ValueError('OFF_GRID')
    if 'received' not in f: f['received']=f.timestamp+MIN
    f=f[(f.timestamp+MIN<=now)&(f.received<=now)]
    size=minutes*MIN
    f['bucket']=f.timestamp//size*size
    g=f.groupby('bucket',sort=True).agg(
        n=('timestamp','size'),unique=('timestamp','nunique'),
        open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),
        volume=('volume','sum'),rd_open=('rd_value','first'),rd_high=('rd_value','max'),
        rd_low=('rd_value','min'),rd_close=('rd_value','last'),available=('received','max'))
    g.index.name='timestamp'
    g=g.reset_index()
    g['closed']=g.timestamp+size
    g['rd_value']=g.rd_close
    g['available']=np.maximum(g.closed,g.available)
    g['complete']=(g.n==minutes)&(g.unique==minutes)&(g.closed<=now)
    return g

def vectors(w):
    # Фиксированный блок из 27 признаков. Последняя точка соответствует закрытию интервала.
    rd,o,h,l,c,v=w.transpose(2,0,1)
    p=np.log(c)
    z=[p[:,-1]-np.log(o[:,-1]),(h[:,-1]-l[:,-1])/c[:,-1],rd[:,-1]]
    for k in ({64:(3,10,30,63),24:(3,6,12,23),4:(1,2,3)})[w.shape[1]]:
        r=np.diff(p[:,-k-1:],axis=1)
        low=l[:,-k:].min(1)
        high=h[:,-k:].max(1)
        z.extend([p[:,-1]-p[:,-k-1],r.std(1),abs(r).mean(1),
                  (c[:,-1]-low)/np.maximum(high-low,1e-12),
                  np.log1p(v[:,-1])-np.log1p(v[:,-k:].mean(1)),rd[:,-1]-rd[:,-1-k]])
    return np.column_stack(z).astype('float32')

def initialize(db):
    db.execute('CREATE TABLE IF NOT EXISTS bars(symbol TEXT,stamp INTEGER,rd REAL,o REAL,h REAL,l REAL,c REAL,v REAL,received INTEGER,PRIMARY KEY(symbol,stamp))')
    db.execute('CREATE TABLE IF NOT EXISTS tf_delivered(model TEXT,symbol TEXT,tf TEXT,stamp INTEGER,PRIMARY KEY(model,symbol,tf,stamp))')

def ingest(db,symbol,rows,now):
    if not valid_symbol(symbol): raise ValueError('INVALID_SYMBOL')
    records=[]
    for stamp,*fields in rows:
        if stamp%MIN or stamp+MIN>now or len(fields)!=6: raise ValueError('INVALID_TIME')
        records.append((symbol,int(stamp),*map(float,fields),int(now)))
    if not records: return 0
    if not valid(np.array([r[2:8] for r in records])).all(): raise ValueError('INVALID_BARS')
    # Сохраняется первая доступная версия каждой минуты. Повторы не добавляют объём.
    cur=db.executemany('INSERT OR IGNORE INTO bars VALUES (?,?,?,?,?,?,?,?,?)',records)
    return cur.rowcount

def load_tf(path):
    art=joblib.load(path)
    if art['schema']!=SCHEMA or art['steps']!=STEPS or art['history']!=HISTORY or art['horizon']!=HORIZON:
        raise ValueError('VERSION')
    return art

def online(db,art,symbol,tf,now):
    if not valid_symbol(symbol): return dict(status='INVALID_KEY')
    if not isinstance(tf,str) or tf not in STEPS: return dict(status='INVALID_SCHEMA')
    width=STEPS[tf]*MIN
    end=now//width*width
    length=HISTORY[tf]
    bound=end-length*width
    data=db.execute('SELECT stamp,rd,o,h,l,c,v,received FROM bars WHERE symbol=? AND stamp>=? AND stamp<? ORDER BY stamp',
                    (symbol,bound,end)).fetchall()
    result=dict(symbol=symbol,timeframe=tf,closed=end,model_version=art['version'],
                feature_schema_version=SCHEMA,windowEndTimestamp=end-width,
                windowCloseTimestamp=end)
    if len(data)!=length*STEPS[tf]:
        return dict(result,status='WARMUP',minutes=len(data),required=length*STEPS[tf])
    g=aggregate(pd.DataFrame(data,columns=FIELDS+['received']),STEPS[tf],now)
    if len(g)!=length or not g.complete.all(): return dict(result,status='GAP')
    if tf not in art['models']: return dict(result,status='INSUFFICIENT_TRAINING_DATA')
    window=g[INPUT_COLUMNS].to_numpy()
    # Обучение использует объём уже агрегированных свечей, а не отдельных минут.
    if not liquid_windows(window): return dict(result,status='LOW_LIQUIDITY')
    x=vectors(window[None])
    with threadpool_limits(limits=1):
        scores=[m.predict_proba(x) for m in art['models'][tf]]
    if len(scores)!=2 or not all(valid_probabilities(v) for v in scores):
        return dict(result,status='MODEL_ERROR')
    p,q=[np.asarray(v[0],dtype=float) for v in scores]
    with db:
        inserted=db.execute('INSERT OR IGNORE INTO tf_delivered VALUES (?,?,?,?)',
            (art['version'],symbol,tf,end)).rowcount
    if not inserted:return dict(result,status='DUPLICATE')
    return dict(result,status='OK',available=int(g.available.max()),createdAt=now,
                predicted_turn_event=EVENT[int(p.argmax())],event_probabilities=dict(zip(EVENT,p)),
                predicted_turn_state=STATE[int(q.argmax())],state_probabilities=dict(zip(STATE,q)))

def bootstrap(db,paths,now):
    initialize(db)
    total=0
    for p in paths:
        f=pd.read_csv(p,dtype={'symbol':str},keep_default_na=False)
        if f.symbol.nunique()!=1 or f.timestamp.duplicated().any(): raise ValueError('AMBIGUOUS_FILE')
        f=f[f.timestamp+MIN<=now]
        if f.empty:continue
        with db:
            total+=ingest(db,f.symbol.iloc[0],f[FIELDS].itertuples(index=False,name=None),now)
    return total

if __name__=='__main__':
    import sys,os
    state=Path(os.environ.get('MS_STATE',ROOT/'private_live/service'))
    state.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(state/'inference.sqlite') as db:
        print(bootstrap(db,sorted(Path(sys.argv[1]).glob('*.csv')),time.time_ns()//1000000))
