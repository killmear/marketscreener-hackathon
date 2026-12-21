"""Stage 2+. Aggregate closed bars, then cut the time axis before any label calculation."""
from pathlib import Path
import numpy as np
from src.common import DATA,M,ROOT,MIN,read,write,digest,valid
from src.data.prepare import BOUNDS,SPLITS
from src.features.builder import build
from .constants import CONFIG as C, TF_MINUTES
from .aggregate import aggregate_arrays, model_series, DERIVED_COLUMNS
from .direction import direction_labels,label_definition as direction_def
from .turn import turn_labels,label_definition as turn_def
from .decision import decision_labels,label_definition as decision_def
from .features import build_features,build_turn_features,feature_schema
from .fusion import DECISION_INPUTS

D=DATA/"extended"
CUT=int(np.datetime64(C["fit_end"],"ms").astype(int))
assert BOUNDS[1]<CUT<BOUNDS[2]


def one(ts,x,sid,tf,split):
    """Output at every ready bar. Labels can be unavailable independently per task."""
    step=TF_MINUTES[tf]*MIN
    mask=(ts>=BOUNDS[split]) & (ts+step<=BOUNDS[split+1])
    ts,x=ts[mask],x[mask]
    if len(ts)<64:
        return None
    seg=np.cumsum(np.r_[True,np.diff(ts)!=step])
    i=np.arange(63,len(ts))
    i=i[seg[i-63]==seg[i]]
    if split==0 and tf=="1m":
        i=i[(ts[i]//MIN+sid)%C["train_stride_1m"]==0]
    if not len(i):
        return None
    h,l,c=x[:,2],x[:,3],x[:,4]
    turn=turn_labels(h,l,c,seg,C["turn_label"])["y"][i-1]
    # The origin is the bar AFTER the turn candidate. No crossing gaps.
    turn[seg[i-1]!=seg[i]]=np.nan
    rows=dict(t=ts[i],sid=np.full(len(i),sid,dtype="int16"),turn=turn)
    if tf=="1m":
        rows["decision"]=decision_labels(h,l,c,seg,C["decision_label"])[i]
        if split:
            rows["main"]=build(x)[i-63]
    else:
        rows["direction"]=direction_labels(c,seg,C["direction_label"])["y"][i]
    features=[]
    for start in range(0,len(i),4096):
        w=x[i[start:start+4096,None]+np.arange(-63,1)[None,:]]
        features.append(np.column_stack([build_features(w),build_turn_features(w)]))
    rows["X"]=np.concatenate(features)
    return rows


def prepare():
    D.mkdir(parents=True,exist_ok=True)
    source=read(M/"dataset-manifest.json")
    files=list(source["symbols"])
    summaries={}
    for tf,minutes in TF_MINUTES.items():
        stats=dict(minutes=minutes,warmup_minutes=64*minutes,observed_buckets=0,complete=0,sha256={},splits={})
        for sid,sym in enumerate(files):
            p=DATA/"processed"/(sym+".npy")
            if tf=="1m" and digest(p)!=source["symbols"][sym]["processed_sha256"]:
                raise ValueError("processed data checksum")
            x=np.load(p)
            t=x[:,0].astype("int64")
            if not valid(x[:,1:]).all() or (np.diff(t)<=0).any():
                raise ValueError("unexpected invalid or duplicate bars")
            if tf!="1m":
                raw=aggregate_arrays(t,x[:,1:],minutes)
                stats["observed_buckets"]+=len(raw["complete"])
                stats["complete"]+=int(raw["complete"].sum())
                folder=D/tf
                folder.mkdir(exist_ok=True)
                name=folder/(sym+".npz")
                np.savez(name,**raw)
                stats["sha256"][sym]=digest(name)
            else:
                stats["observed_buckets"]+=len(t)
                stats["complete"]+=len(t)
        for k,split in enumerate(SPLITS):
            chunks=[]
            for sid,sym in enumerate(files):
                if tf=="1m":
                    a=np.load(DATA/"processed"/(sym+".npy"))
                    ts,x=a[:,0].astype("int64"),a[:,1:]
                else:
                    with np.load(D/tf/(sym+".npz")) as z:
                        s=model_series(z,minutes)
                        ts,x=s["ts"],s["x"]
                row=one(ts,x,sid,tf,k)
                if row is not None:
                    chunks.append(row)
            path=D/f"{tf}-{split}.npz"
            data={key:np.concatenate([q[key] for q in chunks]) for key in chunks[0]} if chunks else {"t":np.array([],dtype="int64")}
            del chunks
            np.savez(path,**data)
            info=dict(rows=len(data["t"]),sha256=digest(path))
            for key in ("turn","direction","decision"):
                if key in data:
                    y=data[key]
                    ok=np.isfinite(y)
                    info[key]=dict(eligible=int(ok.sum()),excluded=int((~ok).sum()),
                       counts=np.bincount(y[ok].astype(int)+1,minlength=3).tolist())
            stats["splits"][split]=info
            print(tf,split,info,flush=True)
            del data
        summaries[tf]=stats
    write(M/"derived-timeframes-manifest.json",dict(version="extended-v2",columns=DERIVED_COLUMNS,
          source=digest(M/"dataset-manifest.json"),bounds=BOUNDS,config=digest(ROOT/"configs/extended.json"),
          sources={p.name:digest(p) for p in sorted(Path(__file__).parent.glob("*.py")) if p.name in
                   ("constants.py","prepare.py","aggregate.py","features.py","turn.py","direction.py","decision.py")},
          symbols=files,timeframes=summaries))
    write(M/"extended-schema.json",dict(input=feature_schema(),direction_htf=direction_def(C["direction_label"]),
        turn=turn_def(C["turn_label"]),decision=decision_def(C["decision_label"]),fusion_columns=DECISION_INPUTS))


def load(tf,split):
    m=read(M/"derived-timeframes-manifest.json")
    p=D/f"{tf}-{split}.npz"
    if (digest(p)!=m["timeframes"][tf]["splits"][split]["sha256"]
        or digest(M/"dataset-manifest.json")!=m["source"] or digest(ROOT/"configs/extended.json")!=m["config"]
        or any(digest(Path(__file__).parent/k)!=v for k,v in m["sources"].items())):
        raise ValueError("Rebuild extended datasets")
    with np.load(p,allow_pickle=False) as z:
        return dict(z)


if __name__=="__main__":
    prepare()
