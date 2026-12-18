import numpy as np
import pytest
from patterns import patterns,NAMES,EVENTS,GROUPS,ema_weights,macd_weights
from events import cooldown

def bars():
    return np.tile([0.,100.,100.,100.,100.,100.],(64,1))

def get(w,k):
    return patterns(w)[0,NAMES.index(k)]

def test_flat():
    r=patterns(bars())
    assert np.isfinite(r).all()
    assert get(bars(),"rsi14")==50
    assert all(get(bars(),name)==0 for name in EVENTS)
    assert len(set(NAMES))==r.shape[1]==28

def test_volume_and_breakout():
    x=bars()
    x[-1]=[0.,100,102,100,101,200]
    assert get(x,"volume_break")==get(x,"breakout")==1
    x[-1,5]=199
    assert get(x,"volume_break")==0
    x[-1,4]=100
    assert get(x,"false_break")==-1
    x[:,5]=0
    assert np.isfinite(patterns(x)).all()

def test_candlestick():
    x=bars()
    x[-2]=[0,100,100,99,99,50]
    x[-1]=[0,99,101,99,101,200]
    assert get(x,"engulf")==1
    x[-1]=[0,99,99.2,98,99.2,200]
    assert get(x,"hammer_star")==1

def test_batch_rd_and_future():
    g=np.random.default_rng(42)
    a=np.stack([bars() for i in range(32)])
    a[:,:,1:5]*=np.exp(g.normal(0,.01,(32,64,1)))
    batch=patterns(a)
    for i in range(len(a)):
        np.testing.assert_allclose(patterns(a[i])[0],batch[i],rtol=1e-6,atol=1e-7)
    a[:,:,0]+=5000
    np.testing.assert_array_equal(batch,patterns(a))
    stream=np.vstack([a[0],a[1]])
    x=patterns(stream[:64])
    stream[64:,1:]*=30
    np.testing.assert_array_equal(x,patterns(stream[:64]))

def test_cooldown():
    s=np.array([0,0,0,0,1,1])
    t=np.array([0,1,9,10,0,11])*60000
    assert cooldown(s,t,np.ones(len(s))).tolist()==[0,3,4,5]

def test_ema_exact():
    def ema(x,k):
        a=[x[0]]
        for v in x[1:]:
            a.append(a[-1]+(v-a[-1])*2/(k+1))
        return np.array(a)
    y=np.linspace(101,83,64)**.5
    np.testing.assert_allclose(y@ema_weights(64,21),ema(y,21)[-1])
    diff=ema(y,12)-ema(y,26)
    np.testing.assert_allclose(y@macd_weights(64),diff[-1]-ema(diff,9)[-1],atol=1e-12)

def test_invalid():
    x=bars()
    with pytest.raises(ValueError):
        patterns(x[:-1])
    x[-1,1]=np.inf
    with pytest.raises(ValueError):
        patterns(x)
