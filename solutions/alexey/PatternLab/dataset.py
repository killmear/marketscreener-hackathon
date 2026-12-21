"""Read the existing project arrays, verify checksums, and join only by symbol and timestamp."""
import os,sys
from pathlib import Path
import numpy as np
LAB=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get("MS_PROJECT",LAB.parent)).resolve()
CACHE=Path(os.environ.get("PATTERN_CACHE", LAB/".cache"))
CACHE.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(PROJECT))
from src.common import DATA,M,ROOT,CFG,digest,read,MIN,write,valid
from src.data.prepare import load,inside
from src.labels.direction import label
from src.features.builder import build
from patterns import patterns,NAMES
assert ROOT==PROJECT

def sample(split):
    sid,t,x,y=load(split)
    if split=="train":
        ix=np.flatnonzero((t//MIN+sid)%CFG["train_stride"]==0)
        ix=ix[np.argsort(t[ix],kind="stable")]
        return sid[ix],t[ix],x[ix],y[ix]
    return sid,t,x,y

def make(split):
    s,t,x,y=sample(split)
    manifest=read(M/"dataset-manifest.json")
    out=np.zeros((len(y),len(NAMES)),dtype="float32")
    fwd=np.zeros((len(y),10),dtype="float64") if split!="train" else None
    ids=np.argsort(s,kind="stable")
    bounds=np.r_[0,np.bincount(s,minlength=len(manifest["symbols"])).cumsum()]
    checked=0
    for i,sym in enumerate(manifest["symbols"]):
        loc=ids[bounds[i]:bounds[i+1]]
        if not len(loc):
            continue
        path=DATA/"processed"/(sym+".npy")
        assert digest(path)==manifest["symbols"][sym]["processed_sha256"]
        rows=inside(np.load(path),split)
        assert valid(rows[:,1:]).all() and (np.diff(rows[:,0])>0).all()
        ix=np.searchsorted(rows[:,0],t[loc])
        assert ix.min()>=63 and ix.max()+10<len(rows)
        assert np.array_equal(rows[ix,0],t[loc])
        assert (rows[ix+10,0]-rows[ix-63,0]==73*MIN).all()
        # Check actual consecutive steps, beyond a span check.
        seg=np.cumsum(np.r_[0,np.diff(rows[:,0])!=MIN])
        assert (seg[ix-63]==seg[ix+10]).all()
        prices=rows[ix[:,None]+np.arange(11),5]
        np.testing.assert_array_equal(label(prices),y[loc])
        if fwd is not None:
            fwd[loc]=prices[:,1:]/prices[:,:1]-1
        for start in range(0,len(ix),2048):
            idx=ix[start:start+2048]
            target=loc[start:start+2048]
            w=rows[idx[:,None]+np.arange(-63,1),1:]
            out[target]=patterns(w)
        np.testing.assert_array_equal(build(w[-1])[0],x[loc[-1]])
        np.testing.assert_allclose(patterns(w[-1])[0],out[loc[-1]],atol=1e-7,rtol=1e-6)
        checked+=1
        if i%50==0:
            print(split,i,flush=True)
    np.save(CACHE/(split+".npy"),out)
    if fwd is not None:
        np.save(CACHE/(split+"_future.npy"),fwd)
    write(LAB/(split+"-audit.json"),dict(source=digest(M/(split+".json")),rows=len(y),symbols=checked,
             columns=NAMES,features=digest(CACHE/(split+".npy")),code=digest(LAB/"patterns.py")))
    print(split,out.shape,checked,flush=True)

if __name__=="__main__":
    for split in (sys.argv[1:] or ["train","validation","test"]):
        make(split)
