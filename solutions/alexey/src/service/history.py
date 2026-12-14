"""Minute journal with validated backfill, gap recovery and deterministic restart."""
import sqlite3
from contextlib import closing
import numpy as np
from src.common import MIN,valid
from src.extended.online import OnlineAggregator

KEEP=65*1440


class History:
    def __init__(self,path):
        self.path=path
        self.cache={}
        with closing(sqlite3.connect(path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS minutes(symbol TEXT,t INTEGER,rd REAL,o REAL,h REAL,
                       l REAL,c REAL,v REAL,PRIMARY KEY(symbol,t))""")

    def ingest(self,symbol,times,rows,now,backfill=False):
        data=np.asarray(rows,dtype="float64")
        if (not times or data.shape!=(len(times),6) or not valid(data).all() or times[-1]+MIN>now
            or any(t<=0 or t%MIN for t in times) or any(t>=u for t,u in zip(times,times[1:]))):
            raise ValueError("INVALID_HISTORY")
        with closing(sqlite3.connect(self.path)) as db,db:
            last=db.execute("SELECT max(t) FROM minutes WHERE symbol=?",(symbol,)).fetchone()[0]
            if last is not None and not backfill and times[-1]<last:
                raise ValueError("OUT_OF_ORDER")
            prior=dict((r[0],r[1:]) for r in db.execute(
                "SELECT t,rd,o,h,l,c,v FROM minutes WHERE symbol=? AND t BETWEEN ? AND ?",
                (symbol,times[0],times[-1])))
            fresh=[]
            for t,row in zip(times,data.tolist()):
                if t in prior:
                    if tuple(row)!=prior[t]:
                        raise ValueError("CONFLICT")
                else:
                    fresh.append((symbol,t,*row))
            db.executemany("INSERT INTO minutes VALUES (?,?,?,?,?,?,?,?)",fresh)
            tail=max(last or 0,times[-1])
            db.execute("DELETE FROM minutes WHERE symbol=? AND t<=?",(symbol,tail-KEEP*MIN))
            agg=self.cache.get(symbol)
            if agg is None or agg.last_ts.get(symbol)!=last or (fresh and fresh[0][1]<=(last or 0)):
                agg=OnlineAggregator()
                for r in db.execute("SELECT t,rd,o,h,l,c,v FROM minutes WHERE symbol=? ORDER BY t",(symbol,)):
                    agg.ingest(symbol,r[0],r[1:])
            else:
                for r in fresh:
                    agg.ingest(symbol,r[1],r[2:])
            self.cache[symbol]=agg
        return agg

    def missing(self,symbol):
        with closing(sqlite3.connect(self.path)) as db:
            ts=[r[0] for r in db.execute("SELECT t FROM minutes WHERE symbol=? ORDER BY t",(symbol,))]
        return [[a+MIN,b-MIN] for a,b in zip(ts,ts[1:]) if b-a>MIN]
