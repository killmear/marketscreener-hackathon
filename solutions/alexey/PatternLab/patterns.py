"""Patterns on CLOSED 64-bar OHLCV windows. No target, symbol, time, RD or fitted preprocessing."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

GROUPS={
 "candles":["hammer_star","engulf","doji","lower_wick","upper_wick","body_fraction"],
 "indicators":["rsi_exit","band_reentry","ema_cross","macd_cross","rsi14","band_z","band_width","ema_gap","macd_hist"],
 "levels":["breakout","volume_break","false_break","close_vs_high","close_vs_low","volume_x","channel_position"],
 "shapes":["double","shoulders","triangle","flag","rsi_divergence","contraction"]
}
NAMES=sum(GROUPS.values(),[])
EVENTS={"hammer_star":"Молот / падающая звезда","engulf":"Поглощение",
        "rsi_exit":"RSI выходит из зоны 30/70","band_reentry":"Возврат внутрь полос Боллинджера",
        "ema_cross":"Пересечение EMA 9/21","macd_cross":"Пересечение MACD и сигнальной линии",
        "breakout":"Пробой диапазона 20 минут","volume_break":"Пробой с объёмом от 2×",
        "false_break":"Ложный пробой","double":"Двойное дно / вершина",
        "shoulders":"Голова и плечи / обратная","triangle":"Пробой сужающегося треугольника",
        "flag":"Продолжение после флага","rsi_divergence":"Расхождение цены и RSI"}

def sign(up,down):
    return up.astype('int8')-down.astype('int8')

def safe(a,b,fill=0.):
    return np.divide(a,b,out=np.full_like(a,fill,dtype=float),where=b!=0)

def ema_weights(n,k):
    alpha=2/(k+1)
    w=alpha*(1-alpha)**np.arange(n-1,-1,-1)
    w[0]/=alpha
    return w

def macd_weights(n):
    w=np.zeros(n)
    for i,weight in enumerate(ema_weights(n,9),1):
        w[:i]+=weight*(ema_weights(i,12)-ema_weights(i,26))
    return ema_weights(n,12)-ema_weights(n,26)-w

def rsi(c):
    diff=np.diff(c[:,-15:],axis=1)
    return 100*safe(np.maximum(0,diff).sum(1),abs(diff).sum(1),.5)

def block(w):
    # W is [batch,64,6] in rd_value,open,high,low,close,volume order.
    o,h,l,c,v=[np.ascontiguousarray(w[:,:,j],dtype=float) for j in range(1,6)]
    last,prev,op,hi,lo=c[:,-1],c[:,-2],o[:,-1],h[:,-1],l[:,-1]
    delta=last-op
    body=abs(delta)
    spread=hi-lo
    upper=hi-np.maximum(op,last)
    lower=np.minimum(op,last)-lo
    past=prev/c[:,-7]-1
    hammer=(past<0)&(lower>=2*body)&(upper<=.2*spread)&(body>0)
    star=(past>0)&(upper>=2*body)&(lower<=.2*spread)&(body>0)
    bull=(prev<o[:,-2])&(delta>0)&(op<=prev)&(last>=o[:,-2])
    bear=(prev>o[:,-2])&(delta<0)&(op>=prev)&(last<=o[:,-2])
    candle=[sign(hammer,star),sign(bull,bear),(spread>0)&(body<=spread*.1),
            safe(lower,spread),safe(upper,spread),safe(delta,spread)]
    a,b=rsi(c),rsi(c[:,:-1])
    ma=c[:,-20:].mean(1)
    std=c[:,-20:].std(1)
    z=safe(last-ma,std)
    old=c[:,-21:-1]
    prior_z=safe(prev-old.mean(1),old.std(1))
    gap=c@(ema_weights(64,9)-ema_weights(64,21))
    oldgap=c[:,:-1]@(ema_weights(63,9)-ema_weights(63,21))
    hist=c@HIST
    oldhist=c[:,:-1]@OLDHIST
    def cross(x,y):
        return sign((x>last*1e-12)&(y<=0),(x< -last*1e-12)&(y>=0))
    indicators=[sign((b<30)&(a>=30),(b>70)&(a<=70)),
                sign((prior_z< -2)&(abs(z)<=2)&(std>0),(prior_z>2)&(abs(z)<=2)&(std>0)),
                cross(gap,oldgap),cross(hist,oldhist),a,z,4*std/ma,gap/last,hist/last]
    top=h[:,-21:-1].max(1)
    bottom=l[:,-21:-1].min(1)
    breakout=sign(last>top,last<bottom)
    vol=safe(v[:,-1],v[:,-21:-1].mean(1))
    levels=[breakout,breakout*(vol>=2),sign((lo<bottom)&(last>=bottom)&(last<=top),
            (hi>top)&(last<=top)&(last>=bottom)),last/top-1,last/bottom-1,np.log1p(vol),
            safe(last-bottom,top-bottom,.5)]
    # Fixed disjoint blocks. Neckline confirmation requires the current close to cross.
    def extrema(j,k):
        return l[:,j:k].min(1),h[:,j:k].max(1)
    l1,h1=extrema(-31,-21)
    l2,h2=extrema(-21,-11)
    l3,h3=extrema(-11,-1)
    near_low=abs(l1/l3-1)<=.0015
    near_high=abs(h1/h3-1)<=.0015
    double=sign(near_low&(h2>np.maximum(l1,l3)*1.002)&(prev<=h2)&(last>h2),
                near_high&(l2<np.minimum(h1,h3)*.998)&(prev>=l2)&(last<l2))
    ls,hs=extrema(-41,-33)
    lb,hb=extrema(-33,-25)
    lm,hm=extrema(-25,-17)
    ld,hd=extrema(-17,-9)
    le,he=extrema(-9,-1)
    neckline_up=np.maximum(hb,hd)
    neckline_dn=np.minimum(lb,ld)
    inverse=(abs(ls/le-1)<=.002)&(lm<np.minimum(ls,le)*.998)&(np.minimum(hb,hd)>np.maximum(ls,le))&(prev<=neckline_up)&(last>neckline_up)
    regular=(abs(hs/he-1)<=.002)&(hm>np.maximum(hs,he)*1.002)&(np.maximum(lb,ld)<np.minimum(hs,he))&(prev>=neckline_dn)&(last<neckline_dn)
    narrowing=(h1>h2)&(h2>h3)&(l1<l2)&(l2<l3)
    tri=narrowing*sign(last>h3,last<l3)
    impulse=c[:,-11]/c[:,-21]-1
    flag=sign((impulse>.004)&(prev<=c[:,-11])&(last>h3),
              (impulse<-.004)&(prev>=c[:,-11])&(last<l3))*((h3-l3)/last<abs(impulse)*.65)
    past_rsi=rsi(c[:,:-10])
    div=sign((last<c[:,-11]*.998)&(a>past_rsi+5),(last>c[:,-11]*1.002)&(a<past_rsi-5))
    shapes=[double,sign(inverse,regular),tri,flag,div,safe(h3-l3,h1-l1,1.)]
    out=np.column_stack(candle+indicators+levels+shapes).astype("float32")
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite patterns")
    return out

HIST=macd_weights(64)
OLDHIST=macd_weights(63)

def patterns(w):
    w=np.asarray(w,dtype=float)
    if w.ndim==2:
        w=w[None,:,:]
    if w.ndim!=3 or w.shape[1:]!=(64,6) or not np.isfinite(w).all() or (w[:,:,1:5]<=0).any():
        raise ValueError("expected valid 64 x 6 windows")
    return block(w)
