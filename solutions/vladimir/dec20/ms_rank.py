"""Aggregate Decision ranks on the fixed 16 December validation period."""
import json
import numpy as np
import pandas as pd
from ms_feed import ROOT,DATA

def reference():
    df=pd.read_csv(DATA/'decision-valid.csv')
    minute=df.t//60000%1440
    assert (df.t//86400000==pd.Timestamp('2026-12-16').value//86400000000000).all()
    assert ((minute>=1263)&(minute<1430)).all()
    assert df.version.nunique()==1
    selected=df[df.decision!=0]
    scores=np.where(selected.decision>0,selected.buy,selected.sell)
    assert np.isfinite(scores).all() and (scores>=.055).all()
    return dict(model=df.version.iloc[0],n=len(scores),date='16.12.2026',
                cut=np.quantile(scores,np.arange(1,101)/100).round(8).tolist())
if __name__=='__main__':
    (ROOT/'rank-reference.json').write_text(json.dumps(reference(),indent=2),encoding='utf8')
