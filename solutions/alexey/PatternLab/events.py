"""Ex-post paths. No learning. Count events with a ten-minute cooldown per symbol and pattern."""
import numpy as np
import pandas as pd
from dataset import CACHE,LAB,MIN,write,read,sample,digest,M
from patterns import EVENTS,NAMES

def cooldown(s,t,sign):
    # First occurrence in chronological order, next ten-minute outcome window cannot overlap.
    indices=np.flatnonzero(sign)
    selected=[]
    last_s=-1
    end=-1
    for i in indices:
        if s[i]!=last_s or t[i]>=end:
            selected.append(i)
            last_s=s[i]
            end=t[i]+10*MIN
    return np.array(selected,dtype=int)

def details(y,outcome,direction,ix):
    if not len(ix):
        return None
    d=direction[ix]
    returns=outcome[ix]*d[:,None]*10000.
    return dict(n=len(ix),mean=returns.mean(0).tolist(),median=np.median(returns,axis=0).tolist(),
                up=int((d==1).sum()),right=(returns[:,9]>0).mean(),unchanged=(returns[:,9]==0).mean(),
                confirmed=(d==y[ix]).mean(),opposite=(d==-y[ix]).mean(),neutral=(y[ix]==0).mean())

def run(split):
    s,t,_,y=sample(split)
    x=np.load(CACHE/(split+".npy"),mmap_mode="r")
    fwd=np.load(CACHE/(split+"_future.npy"),mmap_mode="r")
    days=t//86400000
    out={}
    flat=[]
    for name in EVENTS:
        direction=x[:,NAMES.index(name)]
        ix=cooldown(s,t,direction)
        sections={"all":ix,"up":ix[direction[ix]>0],"down":ix[direction[ix]<0]}
        for day in np.unique(days):
            sections[str(np.datetime64(int(day),"D"))]=ix[days[ix]==day]
        out[name]={"title":EVENTS[name],"raw":int((direction!=0).sum()),"symbols":len(np.unique(s[ix]))}
        for key,idx in sections.items():
            r=details(y,fwd,direction,idx)
            out[name][key]=r
            if r is not None:
                flat.append(dict(pattern=name,title=EVENTS[name],period=key,**{k:v for k,v in r.items() if k not in ("mean","median")},
                    **{a+"_"+str(i+1)+"_bp":z for a in ["mean","median"] for i,z in enumerate(r[a])}))
        a=out[name]["all"]
        if a:
            print(split,name,a["n"],[round(a["mean"][i-1],2) for i in [1,3,5,10]],round(a["median"][9],2),
            round(a["right"],3),round(a["confirmed"],3),round(a["opposite"],3),flush=True)
    write(LAB/(split+"-events.json"),out)
    pd.DataFrame(flat).to_csv(LAB/(split+"-events.csv"),index=False,encoding="utf-8-sig")

if __name__=="__main__":
    for split in ("validation","test"):
        run(split)
