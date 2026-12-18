"""Минутные модели и локальный получатель v1."""
import hashlib
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from ms_feed import ROOT
from ms_features import INPUT_COLUMNS, valid, vector, build_extra

MIN = 60000
CONTRACT = 'model-window-64x6-v1'
VERSION = 'ms-hgb97-107-v1'
EVENT = ['TURN_DOWN','NO_TURN','TURN_UP']
STATE = ['SELL_HOLD','NEUTRAL','BUY_HOLD']

def valid_symbol(symbol):
    """Один и тот же ключ для JSON, UTF-8 и SQLite."""
    return (isinstance(symbol, str) and 0 < len(symbol) <= 64
            and symbol == symbol.strip() and symbol.isprintable())

def liquid_windows(windows):
    """Та же граница, что при обучении. Поддерживает [L,6] и [N,L,6]."""
    volume = np.asarray(windows)[..., 5]
    return np.count_nonzero(volume == 0, axis=-1) <= volume.shape[-1] // 2

def valid_probabilities(scores):
    """Проверка результата одного классификатора до фиксации прогноза."""
    p = np.asarray(scores)
    return (p.shape == (1, 3) and p.dtype.kind in 'iuf' and np.isfinite(p).all()
            and (p >= 0).all() and (p <= 1).all()
            and np.isclose(p.sum(), 1, atol=1e-6, rtol=0))

def check(env, item, now):
    if not isinstance(env,dict) or not isinstance(item,dict) or (
        env.get('contractVersion'),env.get('timeframe'),env.get('lookbackSteps'),
        env.get('featureColumns')) != (CONTRACT,'1m',64,INPUT_COLUMNS):
        return 'INVALID_SCHEMA'
    if item.get('state') != 'READY':
        return 'WARMUP' if item.get('state')=='WARMUP' else 'NOT_READY'
    s,t = item.get('symbol'),item.get('windowEndTimestamp')
    if not valid_symbol(s) or type(t)!=int or t%MIN:
        return 'INVALID_KEY'
    if (item.get('pointsCollected')!=64 or item.get('expectedPoints')!=64 or
        item.get('reason') is not None or item.get('windowStartTimestamp')!=t-63*MIN or
        ('timestamps' in item and item['timestamps']!=list(range(t-63*MIN,t+1,MIN)))):
        return 'GAP'
    if now<t+MIN: return 'NOT_CLOSED'
    if now>t+15*MIN: return 'STALE'
    try:
        raw=item['features']
        w=np.asarray(raw)
        if w.shape!=(64,6) or w.dtype.kind not in 'iuf' or not valid(w).all():
            return 'INVALID_FEATURES'
        # В смешанном JSON-массиве NumPy неявно преобразует true и false в 1 и 0.
        if any(isinstance(v, (bool, np.bool_)) for row in raw for v in row):
            return 'INVALID_FEATURES'
    except (KeyError,ValueError,TypeError,OverflowError):
        return 'INVALID_FEATURES'
    if not liquid_windows(w): return 'LOW_LIQUIDITY'

def choice(p,enter,prev=0,hold=None):
    if prev and p[prev+1]>=hold and p[prev+1]>=p[1-prev]: return prev
    if p[2]>p[0] and p[2]>=enter: return 1
    if p[0]>p[2] and p[0]>=enter: return -1
    return 0

class Engine:
    version=VERSION
    event_threshold=.85
    schema="ms-97-107-v1"
    def __init__(self):
        self.d=joblib.load(ROOT/'artifacts/direction-97.joblib')
        self.e=joblib.load(ROOT/'artifacts/turn/hgb-Общие-turn.joblib')
        assert all(list(m.classes_)==[-1,0,1] for m in (self.e,self.d['model']))
        self.last={}

    def scores(self,windows,times):
        x=np.vstack([vector(w,int(t)) for w,t in zip(windows,times)])[:,self.d['indices']]
        with threadpool_limits(limits=1):
            return (self.e.predict_proba(np.column_stack([x,build_extra(windows)])),
                    self.d['model'].predict_proba(x))

    def predict(self,env,item,now):
        error=check(env,item,now)
        if error: return dict(status=error)
        s,t=item['symbol'],item['windowEndTimestamp']
        last,prev=self.last.get(s,(-1,0))
        if t<=last: return dict(status='DUPLICATE' if t==last else 'OUT_OF_ORDER')
        e,d=self.scores([item['features']],[t])
        if not valid_probabilities(e) or not valid_probabilities(d):
            return dict(status='MODEL_ERROR')
        a=choice(e[0],self.event_threshold)
        b=choice(d[0],self.d['enter'],prev if t-last==MIN else 0,self.d['hold'])
        self.last[s]=(t,b)
        return dict(status='OK',symbol=s,windowEndTimestamp=t,receivedAt=now,
            ageSeconds=(now-t-MIN)/1000,model_version=self.version,feature_schema_version=self.schema,
            input_contract=CONTRACT,output_contract='ms-mock-v1',timeframe='1m',
            windowCloseTimestamp=t+MIN,createdAt=time.time_ns()//1000000,price=item['features'][-1][4],
            processing_id=hashlib.sha256(f'{s}|1m|{t}|{self.version}'.encode()).hexdigest(),
            predicted_turn_event=EVENT[a+1],event_probabilities=dict(zip(EVENT,e[0])),
            predicted_turn_state=STATE[b+1],state_probabilities=dict(zip(STATE,d[0])),
            paperSide=a if a==b and now-t-MIN<=2*MIN and item['features'][-1][5]>0 else 0)
