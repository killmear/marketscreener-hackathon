"""Check paired results by instrument, estimate sensitivity to instrument selection and validate single-window inference."""
import numpy as np
import pandas as pd
import joblib
from dataset import sample,LAB,CACHE,read,write,M,DATA,inside,digest
from experiment import MODELS,config
from patterns import patterns
from src.features.builder import build
from src.models.core import choose,scores

def cm_f1(a):
    tp=np.diagonal(a,axis1=-2,axis2=-1)
    return (2*tp/np.maximum(a.sum(-2)+a.sum(-1),1)).mean(-1)

def run(split):
    sid,t,x,y=sample(split)
    meta=read(M/"dataset-manifest.json")
    keys=list(meta["symbols"])
    syms,pos,idx=np.unique(sid,return_index=True,return_inverse=True)
    stats=read(LAB/(split+".json"))
    counts={}
    rows=[]
    for name in MODELS:
        pred=np.load(CACHE/(split+"_"+name+"_pred.npy"))
        count=np.bincount(idx*9+(y+1)*3+pred+1,minlength=len(syms)*9).reshape(-1,3,3)
        counts[name]=count
        assert np.isclose(cm_f1(count.sum(0)),stats[name]["macro_f1"])
        for si,c,f in zip(syms,count,cm_f1(count)):
            rows.append(dict(symbol=keys[si],model=name,n=c.sum(),macro_f1=f))
    pd.DataFrame(rows).to_csv(LAB/(split+"-symbols.csv"),index=False)
    weights=np.random.default_rng(42).multinomial(len(syms),np.full(len(syms),1/len(syms)),size=2000)
    boot={k:cm_f1((weights@v.reshape(len(syms),9)).reshape(-1,3,3)) for k,v in counts.items()}
    paired={}
    for name in MODELS:
        ref="no_rd" if name.startswith("no_rd") else "base"
        delta=boot[name]-boot[ref]
        d=cm_f1(counts[name])-cm_f1(counts[ref])
        paired[name]=dict(ref=ref,positive=int((d>1e-12).sum()),negative=int((d< -1e-12).sum()),n=len(syms),
                          median_delta=np.median(d),interval=np.quantile(delta,[.025,.975]).tolist())
    write(LAB/(split+"-paired.json"),paired)
    print(split,read(LAB/"locked.json")["selected"],paired[read(LAB/"locked.json")["selected"]])
    if split=="test":
        lock=read(LAB/"locked.json")
        w=[]
        for i in pos:
            sym=keys[sid[i]]
            xraw=inside(np.load(DATA/"processed"/(sym+".npy")),split)
            end=np.searchsorted(xraw[:,0],t[i])+1
            w.append(xraw[end-64:end,1:])
        for name,checksum in lock["artifact_hashes"].items():
            file=LAB/"artifacts"/(name+".joblib")
            assert digest(file)==checksum
            bundle=joblib.load(file)
            ix,j,weight=config(name)
            z=np.stack([np.r_[build(win)[0,ix],patterns(win)[0,j]] for win in w])
            pp=bundle["model"].predict_proba(z)
            np.testing.assert_array_equal(choose(pp,weight),np.load(CACHE/(split+"_"+name+"_pred.npy"))[pos])
        print(len(pos),"single-window checks per artifact")
    for name,r in stats.items():
        print(name,round(r["macro_f1"],6),round(r["accuracy"],5),round(r["balanced_accuracy"],5),
              round(r["switches_1000"],2),round(r["false_1000"],2),
              [round(q["macro_f1"],5) for q in r["daily"].values()])

if __name__=="__main__":
    for split in ("validation","test"):
        run(split)
