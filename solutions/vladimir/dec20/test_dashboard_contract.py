"""Integration checks with synthetic bars and local trusted weights only."""
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent

@unittest.skipUnless((ROOT/'artifacts/release.json').exists(),'local weights required')
class Dashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import dashboard
        cls.app=dashboard
        cls.fixture=json.loads((ROOT/'examples.json').read_bytes())

    def frame(self,n=64):
        return pd.DataFrame(dict(timestamp=np.arange(n)*60000,rd_value=0.,open=10.,high=11.,low=9.,close=10.,volume=1.))

    def test_strict_sources(self):
        for src,tf in [('not-real','1m'),('live','5m'),('record','1h'),('demo','2m')]:
            self.assertIn('error',self.app.payload(src,None,tf,None))

    def test_threshold(self):
        for tf,n in [('1m',64),('5m',320),('4h',24*240),('1D',4*1440)]:
            f=self.frame(n)
            f.loc[:n//2-1,'volume']=0
            rows,_=self.app.compute(f,tf)
            self.assertTrue(rows[-1][6],tf)
            f.loc[:n//2+self.app.STEPS[tf]-1,'volume']=0
            rows,reasons=self.app.compute(f,tf)
            self.assertIsNone(rows[-1][6])
            self.assertEqual(reasons[str(int(rows[-1][0]))],'LOW_LIQUIDITY')
    def test_gap_and_warmup(self):
        f=self.frame(66).drop(index=1)
        rows,reasons=self.app.compute(f,'1m')
        self.assertEqual(reasons['0'],'WARMUP')
        self.assertEqual(reasons[str(64*60000)],'GAP')
        self.assertTrue(rows[-1][-1])
    def test_csv_parity(self):
        f=self.fixture['input']
        item=f['items'][0]
        self.app.model.last.clear()
        expected=self.app.model.predict(f,item,self.fixture['success']['receivedAt'])
        frame=pd.DataFrame(item['features'],columns=self.app.FIELDS[1:])
        frame['timestamp']=np.arange(64)*60000+item['windowStartTimestamp']
        data=frame.to_csv(index=False).encode()
        out=self.app.payload('csv',None,'1m',data)
        y=out['bars'][-1][-1]
        self.assertEqual(self.app.EVENT[y[0]+1],expected['predicted_turn_event'])
        self.assertEqual(y[2],expected['paperSide'])
        np.testing.assert_allclose(y[5],[expected['decision_probabilities'][k] for k in self.app.ACTIONS])
        with self.assertRaises(ValueError):
            self.app.payload('csv',None,'1m',pd.concat([frame,frame]).to_csv(index=False).encode())
    def test_live_validation(self):
        f=json.loads(json.dumps(self.fixture['input']))
        f['items'][0]['features'][0][1]=False
        with patch.object(self.app,'snapshot',return_value=(self.fixture['success']['receivedAt'],f)), patch.object(self.app,'last_fetch',0), patch.object(self.app,'stream',{}):
            self.app.live()
            self.assertFalse(self.app.stream)
    def test_empty_feed(self):
        previous={'TEST':{60000:[60000,10,10,10,10,1,None]}}
        with patch.object(self.app,'snapshot',return_value=(120000,{'items':[]})),patch.object(self.app,'last_fetch',0),patch.object(self.app,'stream',previous):
            result=self.app.payload('live','TEST','1m',None)
            self.assertEqual(result['feedStatus'],'EMPTY')
            self.assertEqual(len(result['bars']),1)

if __name__=='__main__':unittest.main()
